"""Trajectory rewards for KWorld KState episodes, independent of the trainer."""
import math
from statistics import fmean, pstdev


def _case_id(value):
    return str(value).strip().removesuffix('(query)').removeprefix('case:')


def score(record: dict, max_turns: int, turn_weight: float = 0.1,
          progress_weight: float = 0.2, discount: float = 0.9) -> dict:
    """Score actual turns only. Both recovery flags refer to first-retrieval misses.

    turn and progress are unweighted, including when their weight is zero.
    Only the rollout adapter can mark a confirmed invalid KSC generation.
    """
    if type(max_turns) is not int or max_turns < 1:
        raise ValueError('max_turns must be a positive integer')
    if not 0 <= discount <= 1 or not all(
            math.isfinite(w) and w >= 0 for w in (turn_weight, progress_weight)):
        raise ValueError('expected a discount in [0, 1] and finite nonnegative weights')
    failed = record.get('ksc_failure') is True
    status = record['status']
    if not failed and status not in ('completed', 'max_turns', 'information_exhausted'):
        raise ValueError(f'Unscorable episode status {status!r}, retry this rollout')
    turns = record['turns']
    if not 1 <= len(turns) <= max_turns:
        raise ValueError('episode length is inconsistent with max_turns')

    gold = _case_id(record['golden_id'])
    initial = set(map(_case_id, record['initial_retrieval']['case_ids']))
    initial_hit = gold in initial
    previous = 1 / len(initial) if initial_hit else 0.0
    retrieval_recovered = available_recovered = False
    progress = 0.0
    for i, step in enumerate(turns):
        if not initial_hit:
            pool = step.get('retrieval', {}).get('case_ids', [])
            retrieval_recovered |= gold in map(_case_id, pool)
        if failed and i == len(turns) - 1:
            break  # Invalid output is not a transition to an empty set.
        if step.get('status') == 'information_exhausted':
            break
        if step.get('status') in ('error', 'running'):
            raise ValueError('incomplete turn, retry this rollout')
        # The runner preserves the compiled graph on reuse and on budget_top1.
        # Reuse contributes zero delta but still consumes one dialogue turn.
        candidates = set(map(_case_id, step['ksc']['available_cases']))
        current = 1 / len(candidates) if gold in candidates else 0.0
        available_recovered |= not initial_hit and gold in candidates
        progress += discount ** i * (current - previous)
        previous = current

    replies = sum('user_response' in step for step in turns)
    if replies >= max_turns:
        raise ValueError('too many user replies for this dialogue budget')
    completed = status == 'completed' and not failed
    case_correct = completed and bool(record['evaluation']['id_correct'])
    task = float(case_correct and record['evaluation']['correct'])
    turn = -replies / max(1, max_turns - 1) if task else 0.0
    total = -1.0 if failed else task + turn_weight * turn + progress_weight * progress
    return dict(total=total, task=task, turn=turn, progress=progress, replies=replies,
                case_correct=case_correct, initial_hit=initial_hit,
                retrieval_recovered=retrieval_recovered, available_recovered=available_recovered,
                fallback=record.get('completion_reason') == 'budget_top1', ksc_failure=failed)


def advantages(values: list[float]) -> list[float]:
    """Normalize one complete task group using the population standard deviation."""
    if not values or not all(map(math.isfinite, values)):
        raise ValueError('expected a nonempty group of finite rewards')
    std = pstdev(values)
    if not std:
        return [0.0] * len(values)
    # Center first so that even nearly equal rewards give zero-mean advantages.
    offsets = [value - values[0] for value in values]
    mean = fmean(offsets)
    return [(offset - mean) / std for offset in offsets]
