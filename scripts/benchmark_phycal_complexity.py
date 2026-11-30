"""Exact Parameter Count, MACs/FLOPs, GPU/CPU Inference Latency & Offline Calibration Audit
for PhyCal-CP and its lightweight variants (for IEEE TWC / JSAC / TCCN complexity tables).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cpamc.blindspot_denoiser import CausalBlindSpot1D, blindspot_features
from cpamc.models import build_model
from cpamc.noise_calibration import quality_signature
from cpamc.phycal_conformal import PhyCalRankHead
from cpamc.view_mixture import _PinballQuantileMLP, _ViewClassifierMLP, solve_view_simplex_em
from cpamc.quality_adaptation import QualityTeacher
from cpamc.wireless_probes import (
    DEFAULT_NRT_ETAS,
    DEFAULT_PHASE_ANGLES,
    classifier_probes,
    subspace_physics_features,
)


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def count_macs_via_hooks(model: nn.Module, sample_inputs: tuple[torch.Tensor, ...]) -> int:
    """Exact theoretical MACs for Conv1d, Linear, and GRU layers on 1 sample."""
    total_macs = [0]
    hooks = []

    def conv1d_hook(m: nn.Conv1d, inp, out):
        # out: (B, C_out, L_out)
        b, c_out, l_out = out.shape
        k = m.kernel_size[0]
        c_in = m.in_channels // m.groups
        total_macs[0] += int(b * c_out * l_out * c_in * k)

    def linear_hook(m: nn.Linear, inp, out):
        n_rows = int(np.prod(out.shape[:-1]))
        total_macs[0] += int(n_rows * m.in_features * m.out_features)

    def gru_hook(m: nn.GRU, inp, out):
        x = inp[0]
        b, seq_len, inp_size = x.shape if m.batch_first else (x.shape[1], x.shape[0], x.shape[2])
        h = m.hidden_size
        n_dir = 2 if m.bidirectional else 1
        # Standard GRU: 3 gates (r, z, n), each has input->hidden and hidden->hidden matmuls.
        macs_per_step = 3 * (inp_size * h + h * h)
        total_macs[0] += int(b * seq_len * n_dir * m.num_layers * macs_per_step)

    for mod in model.modules():
        if isinstance(mod, nn.Conv1d):
            hooks.append(mod.register_forward_hook(conv1d_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(linear_hook))
        elif isinstance(mod, nn.GRU):
            hooks.append(mod.register_forward_hook(gru_hook))

    model.eval()
    with torch.inference_mode():
        model(*sample_inputs)
    for h in hooks:
        h.remove()
    return int(total_macs[0])


def time_fn_gpu(fn, warmup: int = 50, iters: int = 200) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - t0) / float(iters)


def time_fn_cpu(fn, warmup: int = 20, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return 1000.0 * (time.perf_counter() - t0) / float(iters)


def run_benchmark(out_path: Path = Path('artifacts/phycal_lite_v1/reports/complexity_audit.json')) -> dict:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    x_np_1 = rng.normal(size=(1, 2, 128)).astype(np.float32)
    x_np_256 = rng.normal(size=(256, 2, 128)).astype(np.float32)
    ids_1 = np.array([1001], dtype=np.int64)
    ids_256 = np.arange(1000, 1256, dtype=np.int64)

    resnet = build_model('resnet18', 11, 128).to(device).eval()
    cspm = build_model('cspmnet', 11, 128).to(device).eval()
    blindspot = CausalBlindSpot1D(channels=32).to(device).eval()
    # Note: CSPMNet uses custom F.conv1d in FreeConvSubbandFrontEnd (8 subbands, len 33, complex = 4 real convs) + bmm attention.
    cspm_frontend_macs = 4 * (8 * 128 * 1 * 33) + 128 * 192  # subband complex conv + additive attention bmm

    split_adapter = QualityTeacher(48, 11, 64, 32, True).to(device).eval()
    rank_full = PhyCalRankHead(22, 53, 11, 64, 32).to(device).eval()
    rank_zprobe = PhyCalRankHead(22, 15, 11, 64, 32).to(device).eval()
    rank_alite = PhyCalRankHead(22, 9, 11, 64, 32).to(device).eval()
    rank_full_split = PhyCalRankHead(44, 53, 11, 64, 32).to(device).eval()
    vclf_15 = _ViewClassifierMLP(15, 8, hidden=32).to(device).eval()
    vclf_9 = _ViewClassifierMLP(9, 8, hidden=32).to(device).eval()
    qmlp_15 = _PinballQuantileMLP(15, 6, hidden=32).to(device).eval()
    qmlp_9 = _PinballQuantileMLP(9, 6, hidden=32).to(device).eval()

    x_t1 = torch.from_numpy(x_np_1).to(device)
    x_t256 = torch.from_numpy(x_np_256).to(device)

    models_spec = {
        'ResNet18 (backbone)': (resnet, (x_t1,), 0),
        'CSPMNet (backbone)': (cspm, (x_t1,), cspm_frontend_macs),
        'QualityTeacher (split_cdan adapter)': (split_adapter, (torch.randn(1, 48, device=device),), 0),
        'CausalBlindSpot1D (denoiser)': (blindspot, (x_t1,), 0),
        'PhyCalRankHead (53-d, single fold, CSPM/Orig)': (rank_full, (torch.randn(1, 22, device=device), torch.randn(1, 53, device=device)), 0),
        'PhyCalRankHead (53-d, single fold, split_cdan)': (rank_full_split, (torch.randn(1, 44, device=device), torch.randn(1, 53, device=device)), 0),
        'PhyCalRankHead (15-d ZeroProbe, single fold)': (rank_zprobe, (torch.randn(1, 22, device=device), torch.randn(1, 15, device=device)), 0),
        'PhyCalRankHead (9-d AnalyticLite, single fold)': (rank_alite, (torch.randn(1, 22, device=device), torch.randn(1, 9, device=device)), 0),
        'ViewClassifierMLP (15-d -> 8)': (vclf_15, (torch.randn(1, 15, device=device),), 0),
        'ViewClassifierMLP (9-d -> 8)': (vclf_9, (torch.randn(1, 9, device=device),), 0),
        'PinballQuantileMLP (15-d -> 6, single fold)': (qmlp_15, (torch.randn(1, 15, device=device),), 0),
        'PinballQuantileMLP (9-d -> 6, single fold)': (qmlp_9, (torch.randn(1, 9, device=device),), 0),
    }

    components = {}
    for name, (mod, inp1, extra_macs) in models_spec.items():
        params = count_params(mod)
        macs = count_macs_via_hooks(mod, inp1) + int(extra_macs)
        flops = 2 * macs
        gpu_b1_ms = time_fn_gpu(lambda m=mod, i=inp1: m(*i)) if device == 'cuda' else float('nan')
        inp256 = tuple(t.repeat(256, *([1] * (t.dim() - 1))) for t in inp1)
        gpu_b256_per_frame_ms = (time_fn_gpu(lambda m=mod, i=inp256: m(*i)) / 256.0) if device == 'cuda' else float('nan')

        mod_cpu = mod.to('cpu')
        inp1_cpu = tuple(t.to('cpu') for t in inp1)
        torch.set_num_threads(1)
        cpu_1t_ms = time_fn_cpu(lambda m=mod_cpu, i=inp1_cpu: m(*i), warmup=10, iters=60)
        torch.set_num_threads(4)
        cpu_4t_ms = time_fn_cpu(lambda m=mod_cpu, i=inp1_cpu: m(*i), warmup=10, iters=60)
        mod.to(device)
        components[name] = dict(
            params=params,
            macs_per_frame=macs,
            flops_per_frame=flops,
            gpu_b1_ms=gpu_b1_ms,
            gpu_b256_per_frame_ms=gpu_b256_per_frame_ms,
            cpu_1t_b1_ms=cpu_1t_ms,
            cpu_4t_b1_ms=cpu_4t_ms,
        )

    # Analytical signal-physics feature extraction latency (CPU).
    # Toeplitz 8x8 autocorrelation + eigvalsh + 128-pt FFT ~ 8*128 + 8^3 + 128*log2(128) ~ 2.5K MACs.
    sub_b1_ms = time_fn_cpu(lambda: subspace_physics_features(x_np_1), warmup=20, iters=200)
    sub_b256_pf_ms = time_fn_cpu(lambda: subspace_physics_features(x_np_256), warmup=10, iters=50) / 256.0
    q15_b1_ms = time_fn_cpu(lambda: quality_signature(x_np_1), warmup=20, iters=200)
    q15_b256_pf_ms = time_fn_cpu(lambda: quality_signature(x_np_256), warmup=10, iters=50) / 256.0

    # End-to-end active probe (phase orbit + NRT = 12 extra backbone forwards) on batch=256 (GPU).
    def resnet_score(arr):
        with torch.inference_mode():
            return resnet(torch.from_numpy(arr).to(device)).cpu().numpy()

    def cspm_score(arr):
        with torch.inference_mode():
            return cspm(torch.from_numpy(arr).to(device)).cpu().numpy()

    z0_r = resnet_score(x_np_256)
    z0_c = cspm_score(x_np_256)
    probe_resnet_b256_pf_ms = time_fn_gpu(
        lambda: classifier_probes(x_np_256, ids_256, z0_r, resnet_score, DEFAULT_NRT_ETAS, DEFAULT_PHASE_ANGLES, 2, 42),
        warmup=5, iters=20,
    ) / 256.0
    probe_cspm_b256_pf_ms = time_fn_gpu(
        lambda: classifier_probes(x_np_256, ids_256, z0_c, cspm_score, DEFAULT_NRT_ETAS, DEFAULT_PHASE_ANGLES, 2, 42),
        warmup=5, iters=20,
    ) / 256.0
    bs_b256_pf_ms = time_fn_gpu(lambda: blindspot_features(blindspot, x_np_256, device=device), warmup=10, iters=40) / 256.0

    # Offline View-Simplex EM solver (1024 frames x 8 views).
    p_dummy = rng.dirichlet(np.ones(8), size=1024)
    em_1024_ms = time_fn_cpu(lambda: solve_view_simplex_em(p_dummy, max_iter=200), warmup=5, iters=50)

    # Assemble end-to-end per-frame inference budgets for ResNet18 & CSPMNet across variants.
    def _assemble_variant(backbone_key: str, probe_pf_ms: float) -> dict:
        bb = components[backbone_key]
        bs = components['CausalBlindSpot1D (denoiser)']
        rk_full = components['PhyCalRankHead (53-d, single fold, CSPM/Orig)']
        rk_zp = components['PhyCalRankHead (15-d ZeroProbe, single fold)']
        rk_al = components['PhyCalRankHead (9-d AnalyticLite, single fold)']
        vc15 = components['ViewClassifierMLP (15-d -> 8)']
        vc9 = components['ViewClassifierMLP (9-d -> 8)']
        qm15 = components['PinballQuantileMLP (15-d -> 6, single fold)']
        qm9 = components['PinballQuantileMLP (9-d -> 6, single fold)']

        return {
            'Backbone Only (Source-LAC)': dict(
                extra_params=0,
                total_params=bb['params'],
                backbone_forwards=1,
                total_macs=bb['macs_per_frame'],
                mac_overhead_ratio=1.0,
                gpu_b256_per_frame_ms=bb['gpu_b256_per_frame_ms'],
                cpu_1t_b1_ms=bb['cpu_1t_b1_ms'],
            ),
            'PhyCal-AnalyticLite (9-d Z_sub, 1x backbone, no BS)': dict(
                extra_params=5 * rk_al['params'] + 5 * vc9['params'] + 5 * qm9['params'],
                total_params=bb['params'] + 5 * rk_al['params'] + 5 * vc9['params'] + 5 * qm9['params'],
                backbone_forwards=1,
                total_macs=bb['macs_per_frame'] + 2500 + 5 * (rk_al['macs_per_frame'] + vc9['macs_per_frame'] + qm9['macs_per_frame']),
                mac_overhead_ratio=(bb['macs_per_frame'] + 2500 + 5 * (rk_al['macs_per_frame'] + vc9['macs_per_frame'] + qm9['macs_per_frame'])) / bb['macs_per_frame'],
                gpu_b256_per_frame_ms=bb['gpu_b256_per_frame_ms'] + sub_b256_pf_ms + 5 * (rk_al['gpu_b256_per_frame_ms'] + vc9['gpu_b256_per_frame_ms'] + qm9['gpu_b256_per_frame_ms']),
                cpu_1t_b1_ms=bb['cpu_1t_b1_ms'] + sub_b1_ms + 5 * (rk_al['cpu_1t_b1_ms'] + vc9['cpu_1t_b1_ms'] + qm9['cpu_1t_b1_ms']),
            ),
            'PhyCal-ZeroProbe (15-d Z_sig, 1x backbone + BS)': dict(
                extra_params=bs['params'] + 5 * rk_zp['params'] + 5 * vc15['params'] + 5 * qm15['params'],
                total_params=bb['params'] + bs['params'] + 5 * rk_zp['params'] + 5 * vc15['params'] + 5 * qm15['params'],
                backbone_forwards=1,
                total_macs=bb['macs_per_frame'] + 2500 + bs['macs_per_frame'] + 5 * (rk_zp['macs_per_frame'] + vc15['macs_per_frame'] + qm15['macs_per_frame']),
                mac_overhead_ratio=(bb['macs_per_frame'] + 2500 + bs['macs_per_frame'] + 5 * (rk_zp['macs_per_frame'] + vc15['macs_per_frame'] + qm15['macs_per_frame'])) / bb['macs_per_frame'],
                gpu_b256_per_frame_ms=bb['gpu_b256_per_frame_ms'] + sub_b256_pf_ms + bs_b256_pf_ms + 5 * (rk_zp['gpu_b256_per_frame_ms'] + vc15['gpu_b256_per_frame_ms'] + qm15['gpu_b256_per_frame_ms']),
                cpu_1t_b1_ms=bb['cpu_1t_b1_ms'] + sub_b1_ms + bs['cpu_1t_b1_ms'] + 5 * (rk_zp['cpu_1t_b1_ms'] + vc15['cpu_1t_b1_ms'] + qm15['cpu_1t_b1_ms']),
            ),
            'PhyCal-Full (53-d, 13x backbone + BS)': dict(
                extra_params=bs['params'] + 5 * rk_full['params'] + 5 * vc15['params'] + 5 * qm15['params'],
                total_params=bb['params'] + bs['params'] + 5 * rk_full['params'] + 5 * vc15['params'] + 5 * qm15['params'],
                backbone_forwards=13,
                total_macs=13 * bb['macs_per_frame'] + 4500 + bs['macs_per_frame'] + 5 * (rk_full['macs_per_frame'] + vc15['macs_per_frame'] + qm15['macs_per_frame']),
                mac_overhead_ratio=(13 * bb['macs_per_frame'] + 4500 + bs['macs_per_frame'] + 5 * (rk_full['macs_per_frame'] + vc15['macs_per_frame'] + qm15['macs_per_frame'])) / bb['macs_per_frame'],
                gpu_b256_per_frame_ms=bb['gpu_b256_per_frame_ms'] + sub_b256_pf_ms + q15_b256_pf_ms + bs_b256_pf_ms + probe_pf_ms + 5 * (rk_full['gpu_b256_per_frame_ms'] + vc15['gpu_b256_per_frame_ms'] + qm15['gpu_b256_per_frame_ms']),
                cpu_1t_b1_ms=13 * bb['cpu_1t_b1_ms'] + sub_b1_ms + q15_b1_ms + bs['cpu_1t_b1_ms'] + 5 * (rk_full['cpu_1t_b1_ms'] + vc15['cpu_1t_b1_ms'] + qm15['cpu_1t_b1_ms']),
            ),
        }

    result = dict(
        hardware=dict(
            device=torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu',
            torch_version=torch.__version__,
        ),
        components=components,
        signal_ops_ms=dict(
            subspace_toeplitz_cpu_b1_ms=sub_b1_ms,
            subspace_toeplitz_cpu_b256_pf_ms=sub_b256_pf_ms,
            legacy_quality15_cpu_b1_ms=q15_b1_ms,
            legacy_quality15_cpu_b256_pf_ms=q15_b256_pf_ms,
            blindspot_full_gpu_b256_pf_ms=bs_b256_pf_ms,
            active_probes_12x_resnet_gpu_b256_pf_ms=probe_resnet_b256_pf_ms,
            active_probes_12x_cspmnet_gpu_b256_pf_ms=probe_cspm_b256_pf_ms,
            view_simplex_em_1024_cpu_ms=em_1024_ms,
        ),
        end_to_end_variants=dict(
            resnet18=_assemble_variant('ResNet18 (backbone)', probe_resnet_b256_pf_ms),
            cspmnet=_assemble_variant('CSPMNet (backbone)', probe_cspm_b256_pf_ms),
        ),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(f'Complexity audit saved to {out_path}')
    return result


if __name__ == '__main__':
    run_benchmark()
