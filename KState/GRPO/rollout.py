"""Run synchronous KWorld episodes concurrently against verl's async token servers."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import threading
import time
from uuid import uuid4

from KState.GRPO.common import user_for
from KState.GRPO.environment import FixedModelError
from KState.GRPO.policy import _prompt_ids
from KState.GRPO.reward import score


class TokenServers:
    def __init__(self, handles):
        if not handles:
            raise ValueError("No verl vLLM servers")
        self.handles = handles
        self.busy = [0] * len(handles)
        self.lock = threading.Lock()

    def __call__(self, prompt_ids, params):
        import ray

        with self.lock:
            i = min(range(len(self.handles)), key=self.busy.__getitem__)
            self.busy[i] += 1
        try:
            ref = self.handles[i].generate.remote(
                prompt_ids=prompt_ids, sampling_params=params, request_id=uuid4().hex)
            return ray.get(ref, timeout=900).token_ids
        finally:
            with self.lock:
                self.busy[i] -= 1


class Dialogue:
    """One private action history per attempt. Only KSC output tokens are trainable."""
    def __init__(self, tokenizer, eos, lock, request, fixed, args, seed):
        self.tokenizer, self.eos, self.lock = tokenizer, eos, lock
        self.request, self.fixed, self.args, self.seed = request, fixed, args, seed
        self.calls = []

    def __call__(self, role, prompt, inputs):
        if role in ("pre_policy", "post_policy"):
            return self.fixed(role, prompt, inputs)
        if role not in ("build", "map"):
            raise ValueError(f"Unknown role {role}")
        started = time.perf_counter()
        with self.lock:
            ids = _prompt_ids(self.tokenizer, prompt, inputs)
        if not ids or len(ids) >= self.args.max_length:
            raise ValueError(f"KSC prompt length {len(ids)} exceeds context budget")
        limit = min(self.args.max_new_tokens, self.args.max_length - len(ids))
        # verl 0.6.1 supplies max_tokens itself from the remaining context.
        # Retain at most the configured sampled prefix, including a sampled EOS.
        params = dict(temperature=self.args.temperature, top_p=1.0, top_k=-1,
                      repetition_penalty=1.0, stop_token_ids=sorted(self.eos),
                      seed=(self.seed + len(self.calls)) % (2**63))
        output = list(self.request(ids, params)[:limit])
        if not output:
            raise RuntimeError("Empty KSC generation")
        stop = next((i + 1 for i, tok in enumerate(output) if tok in self.eos), None)
        output = output[:stop]
        if stop is None and len(output) < limit:
            raise RuntimeError("KSC generation stopped without a recognized EOS")
        self.calls.append(dict(role=role, prompt_ids=ids, output_ids=output,
                               repair="repair" in inputs, truncated=stop is None))
        with self.lock:
            text = self.tokenizer.decode(output, skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)
        usage = dict(prompt_tokens=len(ids), completion_tokens=len(output),
                     total_tokens=len(ids) + len(output))
        return text, dict(usage=usage, finish_reason="length" if stop is None else "stop",
                          elapsed_seconds=time.perf_counter() - started)


def sample(index, episode, seed, env, args, make_dialogue, make_user=user_for):
    # The simulator tracks last_call/last_response. Never share it across episodes.
    for retry in range(args.retries + 1):
        generate = make_dialogue(seed)
        try:
            record = env.run(episode, generate, make_user(args), args.user_model, args.max_turns)
            reward = score(record, args.max_turns, args.turn_weight, args.progress_weight, args.discount)
        except FixedModelError as exc:
            record, reward = exc.record, None
        except RuntimeError:
            if retry == args.retries:
                raise
            continue
        if reward is not None and not generate.calls:
            raise RuntimeError("Scored dialogue has no KSC actions")
        trace = record.pop("trace", [])
        return dict(index=index, episode_id=episode["episode_id"], seed=seed,
                    attempts=retry + 1, reward=reward, calls=generate.calls, record=record,
                    stages=dict(Counter(t["stage"] for t in trace)),
                    truncations=sum(c["truncated"] for c in generate.calls))


def collect(manager, tokenizer, eos, fixed, env, tasks, args, step):
    request = TokenServers(manager.server_handles)
    lock = threading.Lock()

    def make_dialogue(seed):
        return Dialogue(tokenizer, eos, lock, request, fixed, args, seed)

    def run(index):
        seed = args.seed + ((step - 1) * count + index) * 10000
        return sample(index, tasks[index // args.group_size], seed, env, args, make_dialogue)

    count = len(tasks) * args.group_size
    manager.wake_up()  # Transfer current actor weights once for the entire batch.
    try:
        with ThreadPoolExecutor(max_workers=min(args.concurrency, count)) as pool:
            return list(pool.map(run, range(count)))
    finally:
        manager.sleep()

