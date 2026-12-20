"""Audit the frozen KWorld inputs and write one public question per verl task."""
import argparse
import fcntl
import json
import math
from pathlib import Path

from KState.GRPO.common import atomic_json, fingerprint, paths_for, sha256
from KState.GRPO.environment import load_tasks
from KState.GRPO.train import select_tasks


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ksc", "pre-merged", "post-merged", "output-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--episodes", type=Path, default=Path("Datasets/OR-ShARC/data/episode/train.json"))
    p.add_argument("--initialization", type=Path, default=Path("artifacts/initialization/train_top5.json"))
    p.add_argument("--corpus", type=Path, default=Path("Datasets/OR-ShARC/data/raw/id2snippet.json"))
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int)
    p.add_argument("--all-train", action="store_true")
    p.add_argument("--dev-fraction", type=float, default=0.1)
    p.add_argument("--test-fraction", type=float, default=0.1)
    p.add_argument("--negative-weight", type=float, default=0.25)
    p.add_argument("--tasks-per-batch", type=int, default=4)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-turns", type=int, default=10)
    p.add_argument("--dry-run", action="store_true")
    return p


def public_row(episode, index):
    # Whitelist fields here. KWorld looks up hidden supervision by ID on its side.
    return dict(data_source="kstate", ability="kstate",
                prompt=[dict(role="user", content=episode["question"])],
                reward_model=dict(style="rule", ground_truth=""),
                extra_info=dict(index=index, episode_id=episode["episode_id"]))


def _write_parquet(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.Table.from_pylist(rows), path)


def _check_existing(directory, expected):
    manifest = directory / "manifest.json"
    parquet = directory / "train.parquet"
    if not manifest.exists() and not parquet.exists():
        return None
    if not manifest.is_file() or not parquet.is_file():
        raise ValueError(f"Incomplete dataset in {directory}. Use a new --output-dir.")
    previous = json.loads(manifest.read_bytes())
    if previous != dict(expected, parquet_sha256=sha256(parquet)):
        raise ValueError(f"Inputs, settings or train.parquet differ in {directory}. Use a new --output-dir.")
    return previous


def prepare(args):
    if (args.tasks_per_batch < 1 or args.group_size < 2 or args.max_turns < 1
            or (args.limit is not None and args.limit < 1)):
        raise ValueError("Require positive counts and --group-size >= 2")
    fractions = (args.dev_fraction, args.test_fraction)
    if not all(math.isfinite(f) and f >= 0 for f in fractions) or sum(fractions) >= 1:
        raise ValueError("Invalid internal holdout fractions")

    models = paths_for(args)
    episodes, _ = load_tasks(args.episodes, args.initialization, args.corpus, training=True,
                             negative_weight=args.negative_weight)
    selected = select_tasks(episodes, args)
    batches, tail = divmod(len(selected), args.tasks_per_batch)
    if tail:
        print(f"Warning: drop_last=True will skip {tail} tasks per epoch. No padding or duplication.")
    if not batches:
        raise ValueError(f"Only {len(selected)} tasks selected. Reduce --tasks-per-batch.")
    print(f"Selected {len(selected)}/{len(episodes)} tasks, {batches} batches per epoch, "
          f"{args.group_size} rollouts per task.")

    paths = ("episodes", "initialization", "corpus", "ksc", "pre_merged", "post_merged")
    config = ("split_seed", "seed", "limit", "all_train", "dev_fraction", "test_fraction",
              "negative_weight", "tasks_per_batch", "group_size", "max_turns")
    manifest = dict(schema_version=1, train_ids=[e["episode_id"] for e in selected],
                    paths={k: str(getattr(args, k).expanduser().resolve()) for k in paths},
                    config={k: getattr(args, k) for k in config}, drop_last=tail,
                    fingerprint=fingerprint(args, models))
    directory = args.output_dir.expanduser().resolve()
    if args.dry_run:
        return _check_existing(directory, manifest) or manifest

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = _check_existing(directory, manifest)
        if previous is not None:
            return previous
        temp = directory / "train.parquet.tmp"
        _write_parquet(temp, [public_row(e, i) for i, e in enumerate(selected)])
        manifest["parquet_sha256"] = sha256(temp)
        temp.replace(directory / "train.parquet")
        atomic_json(directory / "manifest.json", manifest)
        return manifest


def main(argv=None):
    args = parser().parse_args(argv)
    prepare(args)
    print("Input audit passed." if args.dry_run else f"Dataset ready in {args.output_dir}")


if __name__ == "__main__":
    main()
