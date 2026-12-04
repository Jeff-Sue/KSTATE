# Dynamic OR-ShARC episodes

Run from ACL2027_v2. Native train/dev/test splits stay separate. Candidate order
is shuffled deterministically with seed 42. The default accepted counts are
500 / 100 / 100. `--limit` counts accepted episodes after profile checking, not
attempted API calls. There is no `--max-checks`.

```bash
python Datasets/OR-ShARC/data/data_preprocessing.py --model gpt-6.1-sol --limit 500 100 100 --batch-size 4 --workers 2
```

For local batched Qwen generation:

```bash
python Datasets/OR-ShARC/data/data_preprocessing.py --model Qwen3-8B --local-batch-size 2
```

Only test: `--split test --limit 100`. All valid candidates: `--all` (or a limit
of 0). Check raw filtering without any model calls: `--prepare-only`.
Use `--config path/to/config.json` to override `Model/config.local.json`.

Default output is `Datasets/OR-ShARC/data/episode/`:

- `train.json`, `dev.json`, `test.json`: complete accepted subsets.
- `*.partial.json`, `*.progress.json`: incremental checkpoints.
- `profile_cache.json`: completed teacher assessments, reusable on restart.
- `summary.json`: per-split counts, exclusions, hashes and protocol.

Increase train limit later to extend the deterministic prefix and reuse previous
assessments. The model and generation configuration are part of the cache key.
For an API failure, successful sibling calls are cached before stopping. Rerun
the same command after resolving the failure. Rejected profiles do not count
against the accepted-sample limit. No unbounded retry of failed HTTP requests:
API retries remain bounded at five attempts; candidate checking has no call cap.
If candidates are exhausted before reaching the requested count, save partial
results and report failure without replacing an existing final split file.

## Episode meanings and privacy

- `clarification_steps`: history followed by evidence, exact duplicate QA pairs
  removed. It is a reference set of steps toward the answer. Evidence has no
  recorded temporal position, so concatenation does not establish a unique
  historical dialogue order or formally validate a complete logical path.
- `reference_history`: original history question/answer pairs only.
- `evidence`: original scenario-derived annotations, retained for reference.
- `original_scenario`: original unmodified scenario.
- `scenario`: teacher merge of **original scenario + reference_history** only.
- `response`, `golden_id`: evaluation labels, never sent to the profile teacher.

Profile inputs exclude evidence, all gold labels and rule content. Model checking
rejects explicit scenario/history contradictions rather than silently correcting
them. Equal-question contradictory reference answers are excluded structurally.
The profile teacher can still make mistakes; accepted means it passed these
checks, not that its meaning is formally proven correct. Later simulators must
only see scenario and actual new interaction, never reference steps or labels.

`negative_scenario_ids.txt` is migrated from the prior project. It is an external
filter list, not an inference from the final answer. Its content hash is recorded.
Native splits may share rule documents; that is allowed by the dataset's seen-rule
setting. This script checks cross-split utterance-ID overlap, not unseen-document
partitioning. Do not use these test episodes for SFT or GRPO training.

Preparation-only writes `*.candidates.json` and `summary.candidates.json`; these
are raw candidate profiles, not LLM-adapted final episodes.
