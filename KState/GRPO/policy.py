"""Local Qwen3 policies and teacher-forced log probabilities for one KSC action."""
import math
import time

from Model import messages


def load_model(path, device, *, trainable=False):
    """Load one merged checkpoint on this rank. Leave trainable master weights in FP32."""
    import torch
    from transformers import AutoModelForCausalLM

    cuda = torch.device(device).type == 'cuda'
    dtype = torch.bfloat16 if cuda and not trainable else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        str(path), local_files_only=True, torch_dtype=dtype,
        attn_implementation='sdpa', low_cpu_mem_usage=True)
    return model.to(device).requires_grad_(trainable).train(trainable)


def _prompt_ids(tokenizer, prompt, inputs):
    text = tokenizer.apply_chat_template(
        messages(prompt, inputs), tokenize=False, add_generation_prompt=True,
        enable_thinking=False)
    # Some exported templates already supply the non-thinking assistant prefix.
    if text.endswith('<|im_start|>assistant\n'):
        text += '<think>\n\n</think>\n\n'
    return tokenizer.encode(text, add_special_tokens=False)


class Generator:
    """One rollout at a time. Supply an unsharded actor for independent generation."""

    def __init__(self, paths, actor, device, max_length, max_new_tokens, temperature):
        if max_length < 2 or max_new_tokens < 1:
            raise ValueError('Need room for both prompt and completion tokens.')
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError('Temperature must be finite and nonnegative.')
        from transformers import AutoTokenizer

        self.device = device
        self.max_length = max_length
        self.max_new_tokens = max_new_tokens
        self.temperature = float(temperature)
        self.calls = []
        self.tokenizers = {
            key: AutoTokenizer.from_pretrained(str(paths[key]), local_files_only=True)
            for key in ('ksc', 'pre_policy', 'post_policy')}
        self.models = {'ksc': actor}
        for key in ('pre_policy', 'post_policy'):
            self.models[key] = load_model(paths[key], device)

    def __call__(self, role, prompt, inputs):
        import torch
        from transformers import GenerationConfig

        start = time.perf_counter()
        if role not in ('build', 'map', 'pre_policy', 'post_policy'):
            raise ValueError(f'Unknown policy role: {role}')
        key = 'ksc' if role in ('build', 'map') else role
        model, tokenizer = self.models[key], self.tokenizers[key]
        ids = _prompt_ids(tokenizer, prompt, inputs)
        limit = min(self.max_length, model.config.max_position_embeddings)
        if not ids or len(ids) >= limit:
            raise ValueError(f'{role} prompt has {len(ids)} tokens, context limit {limit}.')
        eos = model.generation_config.eos_token_id
        if eos is None:
            eos = tokenizer.eos_token_id
        if eos is None or eos == []:
            raise ValueError(f'{role} has no EOS token.')
        eos = [eos] if isinstance(eos, int) else list(eos)
        pad = tokenizer.pad_token_id
        sample = key == 'ksc' and self.temperature > 0
        # Do not inherit top-k/p or repetition penalties from generation_config.json.
        config = GenerationConfig(
            max_new_tokens=min(self.max_new_tokens, limit - len(ids)),
            eos_token_id=eos, pad_token_id=pad if pad is not None else eos[0],
            use_cache=True, do_sample=sample, temperature=self.temperature if sample else 1.0,
            top_k=0 if sample else None, top_p=1.0, repetition_penalty=1.0)
        tokens = torch.tensor([ids], dtype=torch.long, device=self.device)
        was_training = model.training
        model.eval()
        try:
            with torch.inference_mode(), torch.autocast(
                    'cuda', dtype=torch.bfloat16, enabled=tokens.is_cuda):
                result = model.generate(
                    input_ids=tokens, attention_mask=torch.ones_like(tokens),
                    generation_config=config, use_model_defaults=False, synced_gpus=False)
        finally:
            model.train(was_training)

        output = result[0, len(ids):].tolist()
        if not output:
            raise RuntimeError(f'{role} generated no tokens.')
        stop = next((i + 1 for i, token in enumerate(output) if token in eos), None)
        output = output[:stop]  # Includes sampled EOS, never trailing padding.
        if key == 'ksc':
            self.calls.append(dict(role=role, prompt_ids=ids, output_ids=output,
                                   repair='repair' in inputs, truncated=stop is None))
        raw = tokenizer.decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        usage = dict(prompt_tokens=len(ids), completion_tokens=len(output),
                     total_tokens=len(ids) + len(output))
        return raw, dict(usage=usage, finish_reason='stop' if stop else 'length',
                         elapsed_seconds=time.perf_counter() - start)


def token_logps(model, call, device, temperature):
    """Return one differentiable FP32 log probability per action token, including EOS."""
    import torch
    from torch.utils.checkpoint import checkpoint

    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Log probabilities require a positive sampling temperature.')
    prompt, output = call['prompt_ids'], call['output_ids']
    if not prompt or not output:
        raise ValueError('Cannot score an empty prompt or completion.')
    ids = torch.tensor([prompt + output], dtype=torch.long, device=device)
    n = len(output)
    # The final prompt token predicts output[0]. Project just n hidden states.
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=ids.is_cuda):
        logits = model(input_ids=ids[:, :-1], use_cache=False, return_dict=True,
                       logits_to_keep=n).logits[0, -n:]
    targets = ids[0, -n:]

    def selected(rows, labels):
        return -torch.nn.functional.cross_entropy(rows.float() / temperature, labels,
                                                  reduction='none')

    # Recompute only the FP32 vocabulary reduction in backward, never re-enter FSDP.
    blocks = []
    for rows, labels in zip(logits.split(128), targets.split(128)):
        if rows.requires_grad:
            values = checkpoint(selected, rows, labels, use_reentrant=False, preserve_rng_state=False)
        else:
            values = selected(rows, labels)
        blocks.append(values)
    return torch.cat(blocks)
