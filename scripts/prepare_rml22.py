"""Prepare RML22 and freeze its original native-transfer roles."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from cpamc.data import prepare
from cpamc.rml22_source import backbone, prepare as prepare_roles
from cpamc.utils import digest, file_hash, load_config, read_json

RAW_SHA256 = '36a0e985d8f0f475cab1e6331b086eff43e08f01dc262adffea529be8b5420e5'
PAYLOAD_SHA256 = '6007b5675916eddfa1b22bd808a86867c15a86bf83fc569982ee979a33f306b4'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('data/rml22/RML22.01A'))
    parser.add_argument('--config', type=Path, default=Path('configs/rml22_source.yaml'))
    parser.add_argument('--train-native', action='store_true', help='train the two source-only parent checkpoints')
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_root = Path(cfg['prepared_root'])
    if data_root.name != 'prepared':
        parser.error("prepared_root must use the 'prepared' directory name")
    if file_hash(args.input) != RAW_SHA256:
        raise ValueError('RML22 input does not match the manuscript release SHA-256')
    prepared = prepare('rml22', {
        'artifact_root': str(data_root.parent),
        'datasets': {'rml22': {'path': str(args.input.resolve()),
                               'expected': dict(samples=462000, classes=11, length=128, snrs=21)}},
        'data': dict(split_seed=42, fractions=[0.5, 0.1, 0.2, 0.2], normalize='joint_iq_rms',
                     rms_epsilon=1e-8, chunk_size=4096),
    })
    if read_json(prepared / 'manifest.json')['normalized_payload_sha256'] != PAYLOAD_SHA256:
        raise ValueError('Canonical RML22 I/Q payload does not match the archive')

    root = Path(cfg['artifact_root'])
    cfg['datasets'] = ['rml22']
    roles, manifests = prepare_roles(cfg, root)
    if args.train_native:
        torch.set_num_threads(cfg['threads'])
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        classes = len(manifests['rml22']['classes'])
        identity = digest(dict(config=cfg, iq_sha256=PAYLOAD_SHA256,
                               assignments=read_json(root / 'assignments_sealed.json')['hashes']))
        for source in cfg['domains']:
            backbone('rml22', source, roles['rml22'], cfg, root, identity, classes)


if __name__ == '__main__':
    main()
