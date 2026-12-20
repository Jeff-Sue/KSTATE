"""Greedy KState evaluation for merged SFT or GRPO weights, one worker per rank."""
import argparse
import fcntl
import json
import time
from contextlib import ExitStack
from pathlib import Path

from KWorld.run import save_results, summarize
from KWorld.user_simulator import USER_REPLY_PROTOCOL

from .common import (add_common, atomic_json, fingerprint, finish, paths_for, seed_all,
                     setup, user_for)
from .environment import FixedModelError, load_tasks
from .policy import Generator, load_model
from .reward import score


def _prepare(args, paths, count, stack):
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    lock = stack.enter_context((out / ".lock").open("a"))
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = dict(
        **fingerprint(args, paths), agent="kstate", protocol="frozen_query_initialization_v1",
        user_reply_protocol=USER_REPLY_PROTOCOL, user_model=args.user_model,
        model=f"{paths['pre_policy']} | {paths['post_policy']}", ksc_model=str(paths["ksc"]),
        max_turns=args.max_turns, negative_weight=args.negative_weight, limit=count,
        max_length=args.max_length, max_new_tokens=args.max_new_tokens, seed=args.seed,
        top_k=5, decoding="greedy",
    )
    marker = out / "manifest.json"
    if marker.exists():
        if json.loads(marker.read_bytes()) != manifest:
            raise ValueError(f"Evaluation settings changed. Choose a new --output-dir: {out}")
    else:
        if any(p.name != ".lock" for p in out.iterdir()):
            raise ValueError(f"Refusing to mix results in {out}")
        atomic_json(marker, manifest)
    (out / ".episodes").mkdir(exist_ok=True)


def _worker(args, paths, tasks, env, files, rank, world, device):
    generate = None
    assigned = range(rank, len(tasks), world)
    for n, i in enumerate(assigned, 1):
        ep, file = tasks[i], files[i]
        part = json.loads(file.read_bytes()) if file.exists() else {"attempt_errors": []}
        if "record" in part:
            continue
        prefix = f"[eval rank {rank} {n}/{len(assigned)}] {ep['episode_id']}"
        if generate is None:
            print(f"{prefix} loading models on {device}", flush=True)
            user = user_for(args)
            actor = load_model(paths["ksc"], device)
            generate = Generator(paths, actor, device, args.max_length, args.max_new_tokens, 0.0)
        part["start"] = time.time()
        for attempt in range(args.retries + 1):
            seed_all(args.seed + i)
            generate.calls.clear()
            try:
                row = env.run(ep, generate, user, args.user_model, args.max_turns)
            except FixedModelError as exc:
                row = exc.record  # Count model failures in the denominator.
            except RuntimeError as exc:
                part["attempt_errors"].append(str(exc))
                atomic_json(file, part)
                print(f"{prefix} environment error {attempt + 1}/{args.retries + 1}: {exc}", flush=True)
                continue
            else:
                row["default_reward"] = score(row, args.max_turns)
            for call in row["trace"]:
                if call["stage"] in paths:
                    call["model"] = str(paths[call["stage"]])
            part.update(record=row, end=time.time())
            atomic_json(file, part)
            print(f"{prefix} {row['status']} success={row['evaluation']['correct']}", flush=True)
            break


def _collect(out, tasks, files):
    records, intervals, failed = [], [], []
    for ep, file in zip(tasks, files):
        part = json.loads(file.read_bytes())
        if "record" not in part:
            failed.append(ep["episode_id"])
            continue
        row = part["record"]
        if row["episode_id"] != ep["episode_id"] or row["user_reply_protocol"] != USER_REPLY_PROTOCOL:
            raise ValueError(f"Mismatched saved episode: {file}")
        records.append(row)
        intervals.append((part["start"], part["end"]))
    if failed:
        raise RuntimeError(f"{len(failed)} unfinished environment failures in {out / '.episodes'}. "
                           f"Rerun to retry. First failed ID: {failed[0]}")
    # Union of worker intervals excludes downtime between restarts.
    wall = latest = 0.0
    for start, end in sorted(intervals):
        wall += max(0.0, end - max(latest, start))
        latest = max(latest, end)
    save_results(out, records, wall)
    print(json.dumps(summarize(records), indent=2), flush=True)


def evaluate(args, rank, world, device):
    if args.max_turns < 1 or args.retries < 0 or (args.limit is not None and args.limit < 1):
        raise ValueError("Expected positive turns/limit and nonnegative retries")
    paths = paths_for(args)
    tasks, env = load_tasks(args.episodes, args.initialization, args.corpus, training=False,
                            negative_weight=args.negative_weight)
    tasks = tasks[:args.limit]
    files = [args.output_dir / ".episodes" / f"{i:07d}.json" for i in range(len(tasks))]
    with ExitStack() as stack:
        if rank == 0:
            _prepare(args, paths, len(tasks), stack)
            print(f"Evaluating {len(tasks)} episodes on {world} workers → {args.output_dir}", flush=True)
        if world > 1:
            import torch.distributed as dist
            dist.barrier()
        _worker(args, paths, tasks, env, files, rank, world, device)
        if world > 1:
            dist.barrier()
        if rank == 0:
            _collect(args.output_dir, tasks, files)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common(parser)
    parser.set_defaults(episodes=Path("Datasets/OR-ShARC/data/episode/dev.json"),
                        initialization=Path("artifacts/initialization/dev_top5.json"))
    args = parser.parse_args(argv)
    rank, world, device = setup()
    try:
        evaluate(args, rank, world, device)
    finally:
        finish()


if __name__ == "__main__":
    main()
