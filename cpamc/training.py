from __future__ import annotations

import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import Prepared
from .models import build_model
from .loading import IQDataset, RowStore, loading_config
from .utils import atomic_json, atomic_npz, digest, environment, file_hash, log, now, read_json


def run_root(cfg: dict, dataset: str, model: str, smoke: bool = False) -> Path:
    return Path(cfg["artifact_root"]) / "runs" / dataset / (model + ("_smoke" if smoke else ""))


def runtime(cfg: dict, smoke: bool = False) -> torch.device:
    tc = cfg["training"]
    torch.set_num_threads(int(tc["torch_threads"]))
    device = torch.device(tc["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; set training.device=cpu explicitly for tests")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(bool(tc["deterministic"]))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = bool(tc["deterministic"])
    return device


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state: dict):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path: Path, value: dict):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def training_spec(cfg: dict, data: Prepared, model: str, smoke: bool) -> dict:
    # Including source code identities prevents reusing weights after implementation changes.
    files = [Path(__file__), Path(__file__).with_name("models.py"), Path(__file__).with_name("data.py"),
             Path(__file__).with_name("loading.py")]
    if model == "cspmnet":
        files.append(Path(__file__).resolve().parents[1] / "CSPMNet.py")
    return {"schema": 1, "dataset": data.manifest["spec_hash"], "model": model,
            "training": cfg["training"], "loading": loading_config(cfg), "smoke": cfg["smoke"] if smoke else None,
            "implementation": {p.name: file_hash(p) for p in files},
            "classes": data.classes, "length": data.length}


def loader(data: Prepared, ids: np.ndarray, cfg: dict, smoke: bool, shuffle: bool, seed: int,
           store: RowStore | None = None) -> DataLoader:
    tc = cfg["training"]
    batch_size = cfg["smoke"]["batch_size"] if smoke else tc["batch_size_short" if data.length == 128 else "batch_size_long"]
    # Avoid a single-example training batch, which is incompatible with CSPMNet's head BatchNorm.
    drop = shuffle and len(ids) % batch_size == 1
    generator = torch.Generator().manual_seed(seed)
    if store is None:
        store = RowStore(data.root / "iq.npy", np.sort(np.asarray(ids)), cfg, "loader")
    workers = 0 if store.mode == "ram" else tc["workers"]
    return DataLoader(IQDataset(data, ids, store), batch_size=batch_size, shuffle=shuffle,
                      generator=generator, num_workers=workers, pin_memory=tc["device"].startswith("cuda"),
                      persistent_workers=False, drop_last=drop)


def epoch(model, batches, device, optimizer=None, scaler=None, amp=False) -> dict:
    model.train(optimizer is not None)
    loss_sum = 0.0
    correct = 0
    total = 0
    overflow_steps = 0
    optimizer_steps = 0
    started = time.monotonic()
    last_log = started
    for step, (x, y, _) in enumerate(batches):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(optimizer is not None), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training/validation loss")
        if optimizer is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norms = torch.stack([torch.linalg.vector_norm(p.grad.detach().float()) for p in model.parameters() if p.grad is not None])
            grad_norm = torch.linalg.vector_norm(norms)
            finite = bool(torch.isfinite(grad_norm))
            if not finite and not amp:
                raise FloatingPointError("Non-finite float32 gradients")
            if finite and float(grad_norm) == 0:
                raise RuntimeError("All model gradients are zero")
            # AMP overflows are expected while GradScaler finds a suitable scale.
            # Do not modify the gradients: scaler.step skips non-finite updates.
            overflow_steps += int(not finite)
            optimizer_steps += int(finite)
            scaler.step(optimizer)
            scaler.update()
        loss_sum += float(loss.detach()) * len(y)
        correct += int((logits.argmax(1) == y).sum())
        total += len(y)
        if time.monotonic() - last_log >= 60:
            log(f"{'train' if optimizer else 'validation'} batch {step + 1}/{len(batches)} loss={loss_sum / total:.5f}")
            last_log = time.monotonic()
    if optimizer is not None and optimizer_steps == 0:
        raise FloatingPointError("No finite optimizer steps in the entire epoch")
    return {"loss": loss_sum / total, "accuracy": correct / total, "samples": total,
            "optimizer_steps": optimizer_steps, "amp_overflow_steps": overflow_steps,
            "seconds": time.monotonic() - started}


def train(dataset: str, model_name: str, cfg: dict, smoke: bool = False, stop_after: int | None = None) -> Path:
    data = Prepared(dataset, cfg)
    root = run_root(cfg, dataset, model_name, smoke)
    root.mkdir(parents=True, exist_ok=True)
    spec = training_spec(cfg, data, model_name, smoke)
    spec_hash = digest(spec)
    manifest_path = root / "training.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["spec_hash"] != spec_hash:
            raise RuntimeError(f"Training configuration/code mismatch at {root}; use a new artifact_root")
        if manifest["status"] == "complete":
            if file_hash(root / "best.pt") != manifest["best_sha256"]:
                raise RuntimeError("Best checkpoint content changed")
            log(f"{dataset}/{model_name}: reuse completed training")
            return root
    else:
        manifest = {"spec": spec, "spec_hash": spec_hash, "status": "running", "started": now(),
                    "environment": environment(), "short_run_validation": smoke}
        atomic_json(manifest_path, manifest)
    device = runtime(cfg, smoke)
    seed = cfg["smoke"]["seed"] if smoke else cfg["training"]["seed"]
    seed_all(seed)
    model = build_model(model_name, len(data.classes), data.length).to(device)
    tc = cfg["training"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=tc["scheduler_factor"],
                                                         patience=tc["scheduler_patience"], min_lr=tc["min_lr"])
    amp = bool(tc["amp"] and device.type == "cuda" and model_name == "resnet18")
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    start_epoch, best_loss, bad_epochs, history = 0, float("inf"), 0, []
    if (root / "last.pt").exists():
        checkpoint = torch.load(root / "last.pt", map_location="cpu", weights_only=False)
        if checkpoint["spec_hash"] != spec_hash:
            raise RuntimeError("Resume checkpoint specification mismatch")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch, best_loss, bad_epochs, history = (checkpoint[k] for k in ("epoch", "best_loss", "bad_epochs", "history"))
        restore_rng(checkpoint["rng"])
        log(f"{dataset}/{model_name}: resume epoch {start_epoch}")
    parts = data.run_partitions(cfg, smoke)
    store = RowStore(data.root / "iq.npy", np.sort(np.concatenate([parts["train"], parts["validation"]])),
                     cfg, "train+validation")
    atomic_json(root / "loading.json", store.audit)
    max_epochs = cfg["smoke"]["epochs"] if smoke else tc["max_epochs"]
    for current in range(start_epoch, max_epochs):
        if bad_epochs >= tc["early_stopping_patience"]:
            break
        if stop_after is not None and current >= stop_after:
            return root
        log(f"{dataset}/{model_name}{' smoke' if smoke else ''}: epoch {current + 1}/{max_epochs}")
        batches = loader(data, parts["train"], cfg, smoke, True, seed + current, store)
        train_stats = epoch(model, batches, device, optimizer, scaler, amp)
        validation = epoch(model, loader(data, parts["validation"], cfg, smoke, False, seed, store), device, amp=amp)
        scheduler.step(validation["loss"])
        # Save the actual minimum validation loss, while min_delta controls only patience.
        if validation["loss"] < best_loss:
            save_checkpoint(root / "best.pt", {"model": model.state_dict(), "spec_hash": spec_hash,
                                               "epoch": current + 1, "validation_loss": validation["loss"]})
        reference = history[-1]["patience_reference"] if history else float("inf")
        if validation["loss"] < reference - tc["min_delta"]:
            reference, bad_epochs = validation["loss"], 0
        else:
            bad_epochs += 1
        best_loss = min(best_loss, validation["loss"])
        row = {"epoch": current + 1, "train": train_stats, "validation": validation,
               "lr": optimizer.param_groups[0]["lr"], "bad_epochs": bad_epochs, "patience_reference": reference}
        history.append(row)
        save_checkpoint(root / "last.pt", {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                           "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                                           "epoch": current + 1, "best_loss": best_loss, "bad_epochs": bad_epochs,
                                           "history": history, "rng": rng_state(), "spec_hash": spec_hash})
        atomic_json(root / "history.json", history)
        log(f"{dataset}/{model_name}: val_loss={validation['loss']:.6f} val_acc={validation['accuracy']:.4f} elapsed={train_stats['seconds'] + validation['seconds']:.1f}s")
    manifest.update({"status": "complete", "finished": now(), "epochs": len(history), "best_loss": best_loss,
                     "best_sha256": file_hash(root / "best.pt"),
                     "stop_reason": "early_stopping" if bad_epochs >= tc["early_stopping_patience"] else "max_epochs",
                     "parameter_count": sum(p.numel() for p in model.parameters()),
                     "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None})
    atomic_json(manifest_path, manifest)
    return root


def infer(dataset: str, model_name: str, cfg: dict, smoke: bool = False) -> Path:
    data = Prepared(dataset, cfg)
    root = run_root(cfg, dataset, model_name, smoke)
    manifest = read_json(root / "training.json")
    if manifest["status"] != "complete" or manifest["spec_hash"] != digest(training_spec(cfg, data, model_name, smoke)):
        raise RuntimeError("Inference requires completed, matching training")
    if file_hash(root / "best.pt") != manifest["best_sha256"]:
        raise RuntimeError("Checkpoint digest mismatch")
    spec = {"training": manifest["spec_hash"], "checkpoint_sha256": manifest["best_sha256"],
            "implementation": file_hash(Path(__file__)), "smoke": smoke}
    out = root / "outputs"
    path = out / "manifest.json"
    if path.exists():
        cached = read_json(path)
        if cached["spec_hash"] != digest(spec):
            raise RuntimeError("Output cache specification mismatch")
        for filename, sha in cached["hashes"].items():
            if file_hash(out / filename) != sha:
                raise RuntimeError(f"Output cache content mismatch: {filename}")
        log(f"{dataset}/{model_name}: reuse inference cache")
        return out
    out.mkdir(exist_ok=True)
    device = runtime(cfg, smoke)
    model = build_model(model_name, len(data.classes), data.length).to(device)
    model.load_state_dict(torch.load(root / "best.pt", map_location=device, weights_only=False)["model"])
    model.eval()
    parts = data.run_partitions(cfg, smoke)
    ids = np.sort(np.concatenate([parts["cp"], parts["test"]]))
    store = RowStore(data.root / "iq.npy", ids, cfg, "cp+test inference")
    atomic_json(root / "inference_loading.json", store.audit)
    tmp = out / "logits.partial.npy"
    result = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(ids), len(data.classes)))
    offset = 0
    last_log = time.monotonic()
    # Float32 inference is shared by every CP method.
    with torch.inference_mode():
        for x, _, batch_ids in loader(data, ids, cfg, smoke, False, 0, store):
            logits = model(x.to(device, non_blocking=True)).float().cpu().numpy()
            if not np.isfinite(logits).all():
                raise FloatingPointError("Non-finite inference logits")
            np.testing.assert_array_equal(batch_ids.numpy(), ids[offset:offset + len(x)])
            result[offset:offset + len(x)] = logits
            offset += len(x)
            if time.monotonic() - last_log >= 60:
                log(f"{dataset}/{model_name}: infer {offset}/{len(ids)}")
                last_log = time.monotonic()
    result.flush()
    del result
    os.replace(tmp, out / "logits.npy")
    atomic_npz(out / "metadata.npz", ids=ids, labels=data.labels[ids], snrs=data.snrs[ids],
               cp_ids=parts["cp"], test_ids=parts["test"])
    atomic_json(path, {"spec": spec, "spec_hash": digest(spec), "classes": data.classes,
                       "family_names": data.family_names, "family_ids": data.family_ids,
                       "short_run_validation": smoke,
                       "hashes": {p.name: file_hash(p) for p in (out / "logits.npy", out / "metadata.npz")}})
    log(f"{dataset}/{model_name}: inference complete")
    return out
