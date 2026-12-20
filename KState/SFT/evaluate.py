"""Evaluate merged KSC locally with optional merged pre/post policies using the standard KWorld runner."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from Model import Config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--merged-model', type=Path, default=Path('artifacts/sft/merged'))
    parser.add_argument('--pre-merged', type=Path)
    parser.add_argument('--post-merged', type=Path)
    parser.add_argument('--model', default='gpt-6.1-sol', help='API model for pre/post policy')
    parser.add_argument('--user-model', help='API model for the simulator; defaults to --model')
    parser.add_argument('--config', type=Path, help='API settings; defaults to Model/config.local.json')
    parser.add_argument('--episodes', default='Datasets/OR-ShARC/data/episode/test.json')
    parser.add_argument('--initialization', default='artifacts/initialization/test_top5.json')
    parser.add_argument('--output-dir', default='artifacts/test_ksc_sft_merged')
    parser.add_argument('--limit', type=int, default=8)
    parser.add_argument('--max-turns', type=int, default=5)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--retry-errors', action='store_true')
    parser.add_argument('--devices', help='Comma-separated physical GPU IDs, one process per GPU')
    args = parser.parse_args()
    if args.devices is not None:
        ids = [v.strip() for v in args.devices.split(',')]
        if not all(v.isdecimal() for v in ids) or len(set(map(int, ids))) != len(ids):
            parser.error('Use distinct numeric GPU IDs')
        args.devices = ','.join(str(int(v)) for v in ids)
        os.environ['CUDA_VISIBLE_DEVICES'] = args.devices
        import torch
        if torch.cuda.device_count() != len(ids):
            parser.error(f'Expected {len(ids)} GPUs, found {torch.cuda.device_count()}')
        args.workers = 1


    merged = args.merged_model.expanduser().resolve()
    if not (merged / 'config.json').is_file():
        candidates = sorted(merged.glob('*/config.json'))
        if len(candidates) != 1:
            parser.error('Pass --merged-model pointing to the merged model directory containing config.json')
        merged = candidates[0].parent

    config = asdict(Config.from_file(args.config))
    model_alias = 'ksc-sft-merged'
    user_model = args.user_model or args.model
    config['local_models'] = {model_alias: str(merged)}
    config['local_empty_think_models'] = [model_alias]
    if bool(args.pre_merged) != bool(args.post_merged):
        parser.error('Pass both --pre-merged and --post-merged')
    policy = args.model
    if args.pre_merged:
        policy = 'pre_policy-sft-merged'
        for role, path in [('pre_policy', args.pre_merged), ('post_policy', args.post_merged)]:
            path = path.expanduser().resolve()
            if not (path / 'config.json').is_file():
                parser.error(f'Missing merged model config: {path}')
            config['local_models'][role + '-sft-merged'] = str(path)
        if len(set(config['local_models'].values())) != 3:
            parser.error('Provide three distinct merged directories')
        config['local_empty_think_models'] = list(config['local_models'])
        if args.output_dir == 'artifacts/test_ksc_sft_merged':
            args.output_dir = 'artifacts/test_all_sft_merged'
    if args.model in config['local_models'] or user_model in config['local_models']:
        parser.error('--model and --user-model must name API models')

    with TemporaryDirectory(prefix='ksc-sft-eval-') as temp:
        config_path = Path(temp) / 'config.json'
        config_path.write_text(json.dumps(config), encoding='utf-8')
        command = [
            sys.executable, '-m', 'KWorld.run', '--agent', 'kstate',
            '--config', str(config_path), '--model', policy,
            '--ksc-model', model_alias, '--user-model', user_model,
            '--episodes', args.episodes, '--initialization', args.initialization,
            '--output-dir', args.output_dir, '--limit', str(args.limit),
            '--max-turns', str(args.max_turns), '--workers', str(args.workers),
        ]
        if args.devices:
            command.extend(['--eval-devices', args.devices])
        if args.retry_errors:
            command.append('--retry-errors')
        raise SystemExit(subprocess.run(command).returncode)


if __name__ == '__main__':
    main()
