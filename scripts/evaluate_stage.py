"""Evaluate a completed prediction seal from a fresh reproduction run."""
from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path

from threadpoolctl import threadpool_limits

from cpamc.utils import load_config, read_json

STAGES = (
    'confidence_teachers', 'confidence_adapters', 'adapted_scoring',
    'rank_cdf_calibration', 'rank_residual_calibration', 'physical_probe_calibration',
    'view_mixture_calibration', 'cspmnet_phyadapt', 'phycal_multi_coverage',
    'phycal_baselines', 'phycal_lite', 'multipath_ota', 'phycal_backbones',
    'multipath_ota_extended',
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=sorted(STAGES))
    parser.add_argument('--root', type=Path, help='default: artifact_root from the stage config')
    args = parser.parse_args()
    root = args.root or Path(load_config(Path('configs') / f'{args.stage}.yaml')['artifact_root'])
    checkout = Path(__file__).resolve().parents[1]
    if not root.resolve().is_relative_to(checkout):
        parser.error('evaluation writes reports and requires a run root in this checkout')
    seal_path = root / 'predictions_sealed.json'
    if not seal_path.is_file() or read_json(seal_path).get('target_labels_used') is not False:
        parser.error('finish the label-free prediction seal before evaluation')
    cfg = read_json(root / 'protocol.json')['config']
    module = import_module(f'scripts.evaluate_{args.stage}')
    with threadpool_limits(limits=int(cfg['threads'])):
        module.evaluate(root, cfg)


if __name__ == '__main__':
    main()
