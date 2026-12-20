"""Shared arguments and reproducibility helpers for training and evaluation."""
import hashlib
import json
import os
import random
from datetime import timedelta
from pathlib import Path

from Model import Config, APIModel


def add_common(parser):
    for name in ('ksc', 'pre-merged', 'post-merged', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--episodes', type=Path, default=Path('Datasets/OR-ShARC/data/episode/train.json'))
    parser.add_argument('--initialization', type=Path, default=Path('artifacts/initialization/train_top5.json'))
    parser.add_argument('--corpus', type=Path, default=Path('Datasets/OR-ShARC/data/raw/id2snippet.json'))
    parser.add_argument('--config', type=Path, default=Path('Model/config.local.json'))
    parser.add_argument('--user-model', default='gpt-6.1-sol')
    parser.add_argument('--max-turns', type=int, default=5)
    parser.add_argument('--negative-weight', type=float, default=0.25)
    parser.add_argument('--max-length', type=int, default=16384, help='Per-call context budget')
    parser.add_argument('--max-new-tokens', type=int, default=4096)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--retries', type=int, default=1, help='Extra attempts on environment failures')


def setup():
    import torch
    import torch.distributed as dist
    world = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    if os.environ.get('GRPO_CPU') == '1':
        device = torch.device('cpu')
    else:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required for Qwen3-4B. Use --dry-run to check inputs offline.')
        device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError('This training setup requires BF16 support.')
    if world > 1:
        # Independent dialogue lengths and user API retries can differ across ranks.
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo',
                                timeout=timedelta(minutes=90))
    return rank, world, device


def finish():
    import torch.distributed as dist
    if dist.is_initialized():
        dist.destroy_process_group()


def seed_all(seed):
    import torch
    random.seed(seed)
    torch.manual_seed(seed)


def paths_for(args):
    paths = {'ksc': args.ksc, 'pre_policy': args.pre_merged, 'post_policy': args.post_merged}
    paths = {role: path.expanduser().resolve() for role, path in paths.items()}
    if len(set(paths.values())) != 3:
        raise ValueError('Supply three distinct merged SFT model directories.')
    for role, folder in paths.items():
        if (folder / 'adapter_config.json').exists():
            raise ValueError(f'{role} expects merged weights, not a LoRA adapter: {folder}')
        config = json.loads((folder / 'config.json').read_text())
        if config.get('model_type') != 'qwen3':
            raise ValueError(f'{role} expects dense Qwen3: {folder}')
        required = ['tokenizer_config.json']
        if not (folder / 'tokenizer.json').exists():
            required += ['merges.txt', 'vocab.json']
        for filename in ('model.safetensors', 'pytorch_model.bin'):
            if (folder / filename).is_file():
                required.append(filename)
                break
            index = folder / (filename + '.index.json')
            if index.is_file():
                shards = set(json.loads(index.read_bytes())['weight_map'].values())
                if not shards:
                    raise ValueError(f'Empty weight index: {index}')
                required.extend(shards)
                break
        else:
            raise FileNotFoundError(f'{role}: no full model weights in {folder}')
        for item in required:
            path = folder / item
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f'{role}: missing or empty {path}')
    return paths


def user_for(args):
    config = Config.from_file(args.config)
    if not config.base_url or not config.api_key or not args.user_model.strip():
        raise ValueError('Configure the user simulator in Model/config.local.json and --user-model')
    return APIModel(config)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(args, paths):
    # Avoid loading tens of GB per rank. Weights are identified by absolute path,
    # filename, size and modification time. Hash actual source, data and templates.
    from KState import kstate
    from KWorld import run, retrieval, user_simulator, query_initialization, diagnostics
    import Model
    files = [Path(m.__file__) for m in (kstate, run, retrieval, user_simulator,
                                         query_initialization, diagnostics, Model)]
    files += [p for p in Path(__file__).parent.glob('*.py') if not p.name.startswith('test_')]
    models = {}
    for role, folder in paths.items():
        models[role] = {'path': str(folder), 'files': {
            p.name: [p.stat().st_size, p.stat().st_mtime_ns] if p.suffix in ('.safetensors', '.bin')
            else sha256(p) for p in sorted(folder.iterdir())
            if p.suffix in ('.json', '.bin', '.safetensors', '.jinja', '.txt') and p.is_file()}}
    return dict(models=models, sources={p.parent.name+'/'+p.name: sha256(p) for p in files},
                episodes_sha256=sha256(args.episodes), initialization_sha256=sha256(args.initialization),
                corpus_sha256=sha256(args.corpus))


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    temp.replace(path)
