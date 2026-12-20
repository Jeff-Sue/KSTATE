"""Translate variable-length dialogue trajectories to verl actor batches."""
from collections import Counter
import math


def pack(samples, advantages, world, pad_id, temperature):
    import torch
    from verl import DataProto

    # Each independent Build/Map request needs its own causal context. The row
    # weight must account for every sampled token across ALL calls, repairs included.
    rows, totals = [], {}
    for sample in samples:
        i = sample["index"]
        if i not in advantages:
            continue
        calls = sample["calls"]
        if not calls or i in totals or not math.isfinite(advantages[i]):
            raise ValueError("Invalid active trajectory")
        totals[i] = sum(len(call["output_ids"]) for call in calls)
        for call in calls:
            if (call["role"] not in ("build", "map") or not call["output_ids"]
                    or not call["prompt_ids"]):
                raise ValueError("Expected a nonempty KSC action")
            rows.append((i, call["prompt_ids"], call["output_ids"]))
    if not rows or set(totals) != set(advantages) or world < 1:
        raise ValueError("Inconsistent active trajectory set")

    # verl seq-mean-token-sum ignores all-zero rows. Instead, pad to equal DP
    # shards by repeating the shortest actions and splitting their exact mass.
    order = sorted(range(len(rows)), key=lambda k: len(rows[k][1]) + len(rows[k][2]))
    order.extend(order[j % len(rows)] for j in range(-len(rows) % world))
    copies = Counter(order)
    # Spread long sequences across workers (verl dispatches contiguous shards).
    order.sort(key=lambda k: len(rows[k][1]) + len(rows[k][2]), reverse=True)
    order = [k for rank in range(world) for k in order[rank::world]]
    n = len(order)
    p, r = max(len(row[1]) for row in rows), max(len(row[2]) for row in rows)
    ids = torch.full((n, p + r), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    weight = torch.zeros((n, r), dtype=torch.float32)
    adv = torch.zeros_like(weight)
    for j, k in enumerate(order):
        i, prompt, response = rows[k]
        start, end = p - len(prompt), p + len(response)
        ids[j, start:end] = torch.tensor(prompt + response)
        mask[j, start:end] = 1
        # verl averages over n rows. Thus each dialogue contributes 1 / N,
        # for both the policy and the KL term, regardless of length or copies.
        weight[j, :len(response)] = n / (len(totals) * totals[i] * copies[k])
        adv[j, :len(response)] = advantages[i]
    positions = (mask.cumsum(-1) - 1).clamp_min(0) * mask
    tensors = dict(input_ids=ids, responses=ids[:, p:].contiguous(), attention_mask=mask,
                   position_ids=positions, response_mask=weight, advantages=adv)
    meta = dict(temperature=temperature, global_token_num=mask.sum(-1).tolist())
    return DataProto.from_dict(tensors=tensors, meta_info=meta)


def update(trainer, data):
    """Recompute old and reference log probabilities on identical sampled tokens."""
    import torch
    from verl.utils.metric import reduce_metrics

    actor = trainer.actor_rollout_wg
    data.batch["old_log_probs"] = actor.compute_log_prob(data).batch["old_log_probs"]
    if trainer.use_reference_policy:
        ref = actor if trainer.ref_in_actor else trainer.ref_policy_wg
        data.batch["ref_log_prob"] = ref.compute_ref_log_prob(data).batch["ref_log_prob"]
    for key in ("old_log_probs", "ref_log_prob"):
        if key in data.batch and not torch.isfinite(data.batch[key]).all():
            raise FloatingPointError(f"Nonfinite {key}")
    result = actor.update_actor(data)
    metrics = reduce_metrics(result.meta_info["metrics"])
    stats = {key: float(value) for key, value in metrics.items()}
    if any(not math.isfinite(value) for value in stats.values()):
        raise FloatingPointError(f"Nonfinite actor metrics: {stats}")
    return stats

