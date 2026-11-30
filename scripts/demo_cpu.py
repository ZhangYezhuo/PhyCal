"""Run the PhyCal-Lite pivotal branch on synthetic I/Q using the CPU."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from cpamc.phycal_conformal import kfold_base_splits, pivotal_scores, predict_fold_rank_probs
from cpamc.phycal_lite import fit_lite_simplex_weights, lite_head_spec, nested_lite_rps_recalibrate
from cpamc.phycal_track import train_unified_fold_head
from cpamc.rank_calibration import rank_to_class, true_ranks
from cpamc.unlabeled_cdf import SourceReference, estimate_cdf, scores_from_logits, threshold_from_cdf
from cpamc.utils import atomic_json, load_config
from cpamc.wireless_probes import CHANNEL_VIEWS, channel_view, subspace_physics_features

HEAD = 'phy_analytic_lite'
CLASSES = ('tone-07', 'tone-13', 'tone-19')
TIME = np.arange(128) / 128
MATCHED_FILTERS = np.exp(-2j * np.pi * np.outer([7, 13, 19], TIME))


def synthetic_iq(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    labels = rng.integers(len(CLASSES), size=size)
    phase = rng.uniform(-np.pi, np.pi, size=(size, 1))
    offset = rng.normal(0, 1.8, size=(size, 1))
    frequencies = np.array([7, 13, 19])[labels, None] + offset
    signal = np.exp(1j * (2 * np.pi * frequencies * TIME + phase))
    noise = rng.normal(size=(2, *signal.shape)) * 0.15
    iq = np.stack((signal.real, signal.imag), axis=1) + noise.transpose(1, 0, 2)
    rms = np.sqrt(np.sum(iq**2, axis=1).mean(axis=1))
    return (iq / rms[:, None, None]).astype(np.float32), labels


def extract(iq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    response = (iq[:, 0] + 1j * iq[:, 1]) @ MATCHED_FILTERS.T / len(TIME)
    scores = scores_from_logits(8 * np.abs(response)**2)
    features = -np.sort(scores, axis=1).astype(np.float32)
    # The shared feature layout reserves the leading columns for the Full
    # variant's quality statistics. The Lite head only reads its nine columns.
    columns = list(lite_head_spec(HEAD)['phys_cols'])
    physical = np.zeros((len(iq), columns[-1] + 1), dtype=np.float32)
    physical[:, columns] = subspace_physics_features(iq)
    return scores, features, physical


def fit_and_predict(nominal: float) -> dict:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(314)
    source_iq, source_y = synthetic_iq(160, rng)
    target_iq, _ = synthetic_iq(160, rng)
    source_ids = np.arange(len(source_iq))
    target_ids = np.arange(1_000, 1_000 + len(target_iq))
    adaptation, calibration, test = slice(0, 64), slice(64, 128), slice(128, None)

    source_views = [extract(channel_view(source_iq, view, 100 + i)) for i, view in enumerate(CHANNEL_VIEWS)]
    source_scores, source_content, source_phys = map(np.stack, zip(*source_views))
    source_ranks = np.stack([true_ranks(scores, source_y) for scores in source_scores])
    received = channel_view(target_iq, CHANNEL_VIEWS[3], 201)
    target_scores, target_content, target_phys = extract(received)
    # Generate forward-degradation pairs from received A frames.
    target_a = received[adaptation]
    noisy_views = [extract(channel_view(target_a, dict(kind='awgn', power=power), 210 + i))
                   for i, power in enumerate((0.316227766, 1.0))]
    noisy_content = np.stack([entry[1] for entry in noisy_views])
    noisy_phys = np.stack([entry[2] for entry in noisy_views])
    folds = kfold_base_splits(source_ids, n_folds=5, seed=42)
    columns = list(lite_head_spec(HEAD)['phys_cols'])
    cfg = load_config(Path(__file__).resolve().parents[1] / 'configs/multipath_ota.yaml')
    cfg.update(head_epochs=8, minimum_epochs=4, warmup_epochs=2, source_patience=4, head_batch=64)

    oof_rank = np.empty_like(source_scores)
    target_folds = []
    with TemporaryDirectory(prefix='phycal-demo-') as work:
        for fold in folds:
            index = fold['fold']
            fit, selection, heldout = (fold[key] for key in ('fit_ids', 'selection_ids', 'oof_ids'))
            checkpoint = train_unified_fold_head(
                source_content[:, fit], source_phys[:, fit][..., columns], source_scores[:, fit], source_ranks[:, fit],
                source_content[:, selection], source_phys[:, selection][..., columns],
                source_scores[:, selection], source_ranks[:, selection],
                target_content[adaptation], target_phys[adaptation][:, columns],
                noisy_content, noisy_phys[..., columns],
                cfg, Path(work) / f'fold-{index}', 'synthetic-cpu-demo', 50 + index, HEAD,
            )
            for view in range(len(CHANNEL_VIEWS)):
                oof_rank[view, heldout] = predict_fold_rank_probs(
                    checkpoint, source_content[view, heldout], source_phys[view, heldout][:, columns],
                )
            target_folds.append(predict_fold_rank_probs(checkpoint, target_content, target_phys[:, columns]))

    weights, diagnostics = fit_lite_simplex_weights(source_phys, target_phys[adaptation], HEAD)
    source_rank, target_rank = nested_lite_rps_recalibrate(
        oof_rank, np.mean(target_folds, axis=0), source_scores, source_ranks,
        source_phys, target_phys, source_ids, folds, HEAD,
    )
    source_posteriors = [rank_to_class(rank, scores) for rank, scores in zip(source_rank, source_scores)]
    target_posterior = rank_to_class(target_rank, target_scores)
    source_pivots = np.concatenate([
        pivotal_scores(scores, post, source_ids, seed=900 + 1000 * view)
        for view, (scores, post) in enumerate(zip(source_scores, source_posteriors))
    ])
    reference = SourceReference(
        np.tile(source_ids, len(CHANNEL_VIEWS)), source_pivots,
        np.tile(source_y, len(CHANNEL_VIEWS)), weights * len(source_pivots),
    )
    calibration_scores = pivotal_scores(
        target_scores[calibration], target_posterior[calibration], target_ids[calibration], seed=900,
    )
    estimate = estimate_cdf(
        calibration_scores, target_posterior[calibration], reference, np.concatenate(source_posteriors), True,
    )
    threshold = threshold_from_cdf(estimate, nominal, len(calibration_scores))
    test_scores = pivotal_scores(target_scores[test], target_posterior[test], target_ids[test], seed=900)
    keep = test_scores <= threshold
    return dict(
        synthetic=True, method='PhyCal-Lite-Piv', nominal_coverage=nominal,
        threshold=float(threshold), source_ess=diagnostics['ess_base'],
        channel_weights=dict(zip((view['name'] for view in CHANNEL_VIEWS), diagnostics['view_weights'])),
        average_set_size=float(keep.sum(axis=1).mean()),
        predictions=[
            dict(id=int(frame_id), prediction_set=[label for label, present in zip(CLASSES, row) if present])
            for frame_id, row in zip(target_ids[test], keep)
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nominal', type=float, default=0.90)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not 0 < args.nominal < 1:
        parser.error('--nominal must be strictly between 0 and 1')
    result = fit_and_predict(args.nominal)
    if args.output:
        atomic_json(args.output, result)
    print('Synthetic I/Q example with three toy classes')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
