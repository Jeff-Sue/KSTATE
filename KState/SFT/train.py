"""Single-node Qwen3 LoRA training with one process per GPU."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

from .export import ROOT, ROLES, read, dump, digest


def prepare(args):
    settings = read(args.config)['sft']
    data_dir, output_dir, role, smoke = args.data_dir, args.output_dir, args.role, args.smoke
    train, dev = read(data_dir / f'{role}_train.json'), read(data_dir / f'{role}_dev.json')
    if not train:
        raise ValueError(f'{role} train split is empty')
    model = settings['model_name_or_path'].strip()
    if model:
        model = str((ROOT / Path(model).expanduser()).resolve())
    config = {
        'model_name_or_path': model, 'trust_remote_code': False,
        'stage': 'sft', 'do_train': True, 'finetuning_type': 'lora',
        'lora_target': 'all', 'lora_rank': settings['lora_rank'], 'lora_alpha': settings['lora_alpha'],
        'lora_dropout': 0.05, 'template': 'qwen3', 'enable_thinking': False,
        'dataset_dir': str(data_dir.resolve()), 'dataset': f'{role}_train',
        'cutoff_len': settings['cutoff_len'], 'train_on_prompt': False, 'mask_history': True,
        'packing': False, 'overwrite_cache': True, 'preprocessing_num_workers': 8,
        'output_dir': str(output_dir.resolve()), 'overwrite_output_dir': False,
        'per_device_train_batch_size': 1 if smoke else args.batch_size,
        'per_device_eval_batch_size': 1 if smoke else args.eval_batch_size,
        'group_by_length': True, 'optim': 'adamw_torch_fused', 'tf32': True,
        'dataloader_num_workers': 2, 'dataloader_pin_memory': True,
        'include_effective_tokens_per_second': True, 'use_cache': False,
        'disable_gradient_checkpointing': args.no_gradient_checkpointing,
        'gradient_accumulation_steps': 1 if smoke else args.grad_accum,
        'learning_rate': settings['learning_rate'], 'num_train_epochs': settings['num_train_epochs'],
        'lr_scheduler_type': 'cosine', 'warmup_ratio': 0.1,
        'bf16': True, 'gradient_checkpointing': not args.no_gradient_checkpointing, 'flash_attn': 'sdpa',
        'ddp_find_unused_parameters': False, 'ddp_timeout': 1800,
        'logging_steps': 1, 'save_strategy': 'steps', 'save_steps': 1 if smoke else 100,
        'save_total_limit': 3, 'save_only_model': False, 'report_to': 'none',
        'disable_tqdm': False, 'seed': 42, 'data_seed': 42,
    }
    if dev:
        config.update(eval_dataset=f'{role}_dev', do_eval=True, eval_strategy='steps',
                      eval_steps=config['save_steps'])
    if smoke:
        config['max_steps'] = 2
    for key in ['cutoff_len', 'lora_rank', 'lora_alpha', 'gradient_accumulation_steps']:
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if config['learning_rate'] <= 0 or config['num_train_epochs'] <= 0:
        raise ValueError('learning_rate and num_train_epochs must be positive')
    return config, train, dev


def verify_encoding(source_ids, target_ids, actual_ids, labels, cutoff):
    if not target_ids or len(source_ids) + len(target_ids) > cutoff:
        raise ValueError(f'length {len(source_ids)+len(target_ids)} exceeds cutoff {cutoff}, or empty target; no truncation allowed')
    if actual_ids != source_ids + target_ids:
        raise ValueError('training processor changed/truncated the sequence')
    if labels != [-100] * len(source_ids) + target_ids:
        raise ValueError('loss mask must supervise exactly the completion')


def preflight(config, splits):
    model = config['model_name_or_path']
    print(config)
    print(model)
    if not model or not Path(model).is_dir():
        raise ValueError('Fill sft.model_name_or_path in Model/config.json with a local Qwen3-4B directory')
    if importlib.metadata.version('llamafactory') != '0.9.3':
        raise ValueError('Use the pinned LLaMA-Factory 0.9.3 environment in requirements.txt')
    if not (Path(model) / 'tokenizer.json').is_file() and not all(
            (Path(model) / f).is_file() for f in ('vocab.json', 'merges.txt')):
        raise ValueError(f'Missing Qwen tokenizer files in {model}; see readme.md')
    from transformers import AutoTokenizer
    from llamafactory.hparams import DataArguments
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
    model_config = read(Path(model) / 'config.json')
    if model_config.get('model_type') != 'qwen3':
        raise ValueError('This configuration targets dense Qwen3; check the model directory')
    if config['cutoff_len'] > model_config.get('max_position_embeddings', config['cutoff_len']):
        raise ValueError('cutoff_len exceeds model context length')
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    args = DataArguments(template='qwen3', enable_thinking=False, train_on_prompt=False,
                         mask_history=True, cutoff_len=config['cutoff_len'])
    template = get_template_and_fix_tokenizer(tokenizer, args)
    if template.efficient_eos:
        raise ValueError('Unexpected template; recheck loss masking before training')
    processor = SupervisedDatasetProcessor(template, tokenizer, None, args)
    def check(rows):
        kept = []
        for row in rows:
            msgs = row['messages']
            if [m['role'] for m in msgs] != ['system', 'user', 'assistant']:
                raise ValueError('expected one system/user/assistant call per sample')
            system = msgs[0]['content']
            source, target = template.encode_multiturn(tokenizer, msgs[1:], system=system)[0]
            if len(source) + len(target) > config['cutoff_len']:
                continue
            ids, labels = processor._encode_data_example(msgs[1:2], msgs[2:], system, None, [], [], [])
            verify_encoding(source, target, ids, labels, config['cutoff_len'])
            kept.append(row)
        print(f'Kept {len(kept)}/{len(rows)} samples within cutoff', flush=True)
        return kept


    return [check(rows) for rows in splits]


def resume_checkpoint(output_dir):
    candidates = []
    for path in output_dir.glob('checkpoint-*'):
        suffix = path.name.removeprefix('checkpoint-')
        if suffix.isdigit() and all((path / f).is_file() for f in ['trainer_state.json', 'optimizer.pt', 'scheduler.pt', 'adapter_model.safetensors']):
            candidates.append((int(suffix), path))
    return str(max(candidates)[1].resolve()) if candidates else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'Model/config.json')
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--role', choices=ROLES, default='ksc')
    parser.add_argument('--devices', default=os.getenv('CUDA_VISIBLE_DEVICES', '0,1,2,3,4,5,6,7'))
    parser.add_argument('--smoke', action='store_true', help='two optimizer steps')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='no model/framework required; print resolved config only')
    mode.add_argument('--check', action='store_true', help='tokenizer and real training-processor checks only; no model weights')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--eval-batch-size', type=int, default=4)
    parser.add_argument('--grad-accum', type=int, default=1)
    parser.add_argument('--no-gradient-checkpointing', action='store_true')
    args = parser.parse_args()
    devices = [x.strip() for x in args.devices.split(',')]
    if not all(x.isdecimal() for x in devices) or len(set(map(int, devices))) != len(devices):
        parser.error('specify distinct numeric GPU IDs')
    if min(args.batch_size, args.eval_batch_size, args.grad_accum) < 1:
        parser.error('batch sizes and gradient accumulation must be positive')
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(devices)
    cfg, train, dev = prepare(args)
    batch = len(devices) * cfg['per_device_train_batch_size'] * cfg['gradient_accumulation_steps']
    if args.dry_run:
        print(json.dumps(dict(training_config=cfg, devices=devices, global_batch_size=batch,
                              train=len(train), dev=len(dev)), indent=2))
        return

    print(f'GPUs={len(devices)} global batch={batch}', flush=True)
    original = len(train) + len(dev)
    # Load the tokenizer once. Keep the split boundary even after length filtering.
    train, dev = preflight(cfg, (train, dev))
    if not train or (cfg.get('do_eval') and not dev):
        parser.error('split empty after length filtering')
    if args.check:
        return

    import torch
    if torch.cuda.device_count() != len(devices):
        parser.error('visible CUDA count differs from --devices')
    for i, device in enumerate(devices):
        props = torch.cuda.get_device_properties(i)
        print(f'GPU {device}: {props.name} {props.total_memory / 2**30:.1f} GiB')
        if props.major < 8:
            parser.error('native BF16 required')
        if props.major == 12 and 'sm_120' not in torch.cuda.get_arch_list():
            parser.error('install a Blackwell-compatible PyTorch build (see cu128 in readme.md)')
    model = Path(cfg['model_name_or_path'])
    if not (model / 'model.safetensors').is_file():
        index = read(model / 'model.safetensors.index.json')
        for shard in set(index['weight_map'].values()):
            if not (model / shard).is_file():
                parser.error(f'missing model shard: {shard}')

    out = args.output_dir
    control = out.with_name(out.name + '.sft')
    info = read(args.data_dir / 'dataset_info.json')
    signature = digest([cfg, devices, train, dev, info, read(model / 'config.json')])
    stamp = control / 'run.json'
    if stamp.exists() and read(stamp)['signature'] != signature:
        parser.error('data or configuration changed; use a new output directory')
    if out.exists() and any(out.iterdir()):
        if not stamp.exists():
            parser.error('unknown output directory; use a new one')
        if read(stamp).get('completed') and (out / 'adapter_config.json').exists():
            print('Already completed:', out)
            return
        checkpoint = resume_checkpoint(out)
        if not checkpoint:
            parser.error('no complete checkpoint; use a new output directory')
        cfg['resume_from_checkpoint'] = checkpoint

    control.mkdir(parents=True, exist_ok=True)
    if len(train) + len(dev) < original:
        filtered = control / 'filtered'
        filtered.mkdir(exist_ok=True)
        for split, rows in [('train', train), ('dev', dev)]:
            dump(filtered / f'{args.role}_{split}.json', rows)
        dump(filtered / 'dataset_info.json', {k: info[k] for k in
             (f'{args.role}_train', f'{args.role}_dev')})
        cfg['dataset_dir'] = str(filtered.resolve())
    resolved = control / 'train.json'
    dump(resolved, cfg)
    dump(stamp, dict(signature=signature, completed=False))
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                    f'--nproc-per-node={len(devices)}', '--module', 'llamafactory.launcher',
                    str(resolved.resolve())], check=True)
    if not (out / 'adapter_config.json').is_file():
        parser.error('trainer exited without saving an adapter')
    dump(stamp, dict(signature=signature, completed=True))


if __name__ == '__main__':
    main()
