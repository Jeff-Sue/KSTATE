"""Keep verl's Ray/FSDP2 workers and optimizer. Replace the single-prompt loop."""
import json
from pathlib import Path
import time
from types import SimpleNamespace

from omegaconf import OmegaConf
import ray
from transformers import GenerationConfig
from verl.single_controller.base.decorator import make_nd_compute_dataproto_dispatch_fn, register
from verl.single_controller.ray import RayWorkerGroup
from verl.trainer.main_ppo import TaskRunner
from verl.trainer.ppo.ray_trainer import RayPPOTrainer, Role
from verl.utils import hf_tokenizer
from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker

from KState.GRPO.common import atomic_json
from KState.GRPO.environment import load_tasks
from KState.GRPO.train import group_info, save_rollouts
from .batch import pack, update
from .fixed import FixedPolicies
from .rollout import collect


class DialogueWorker(AsyncActorRolloutRefWorker):
    def __init__(self, *args, **kwargs):
        import torch
        super().__init__(*args, **kwargs)
        torch.manual_seed(self.config.kstate_seed)  # before PEFT initializes LoRA A

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    def update_actor(self, data):
        # The number of calls per rollout is unknown at configuration time.
        # Use one whole local shard per PPO epoch, with verl dynamic microbatches.
        cfg = self.actor.config
        initial = cfg.ppo_mini_batch_size
        cfg.ppo_mini_batch_size = len(data)
        try:
            result = super().update_actor(data)
            # dp_actor already applies microbatch weights to both losses.
            metrics = result.meta_info["metrics"]
            for key in ("actor/pg_loss", "actor/kl_loss"):
                if key in metrics:
                    metrics[key] = sum(metrics[key]) / cfg.ppo_epochs
            return result
        finally:
            cfg.ppo_mini_batch_size = initial


class KStateRunner(TaskRunner):
    def run(self, config):
        self.role_worker_mapping[Role.ActorRollout] = ray.remote(DialogueWorker)
        self.add_ref_policy_worker(config, AsyncActorRolloutRefWorker)
        trainer = DialogueTrainer(
            config=config,
            tokenizer=hf_tokenizer(config.actor_rollout_ref.model.path),
            role_worker_mapping=self.role_worker_mapping,
            resource_pool_manager=self.init_resource_pool_mgr(config),
            ray_worker_group_cls=RayWorkerGroup,
        )
        trainer.init_workers()
        trainer.fit()


class DialogueTrainer(RayPPOTrainer):
    def commit(self, out, state, sample_only):
        if not sample_only:
            self._save_checkpoint()
            actor = out / f"global_step_{self.global_steps}" / "actor"
            model = self.config.actor_rollout_ref.model
            atomic_json(actor / "kstate_export.json", dict(
                ksc=model.path, lora_rank=model.lora_rank, lora_alpha=model.lora_alpha,
                target_modules=model.target_modules))
        # Only advance our cursor after actor, optimizer, dataloader and metadata.
        atomic_json(out / "progress.json", state)

    def fit(self):
        args = SimpleNamespace(**OmegaConf.to_container(self.config.kstate, resolve=True))
        out = Path(args.output_dir)
        for name in ("metrics", "rollouts"):
            (out / name).mkdir(exist_ok=True)
        rows, env = load_tasks(Path(args.episodes), Path(args.initialization), Path(args.corpus),
                               training=True, negative_weight=args.negative_weight)
        episodes = {row["episode_id"]: row for row in rows}
        expected = json.loads((out / "manifest.json").read_bytes())["train_ids"]
        if len(self.train_dataset) != len(expected):
            raise ValueError("verl dataset differs from the audited split")
        fixed = FixedPolicies(args.pre_merged, args.post_merged, args.pre_url, args.post_url,
                              args.max_length, args.max_new_tokens)
        fixed.check()
        eos = GenerationConfig.from_pretrained(args.ksc, local_files_only=True).eos_token_id \
            if (Path(args.ksc) / "generation_config.json").is_file() else None
        eos = set(eos if isinstance(eos, list) else [eos])
        eos.add(self.tokenizer.eos_token_id)
        eos.discard(None)
        if not eos:
            raise ValueError("KSC needs an EOS token")
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = min(eos)

        self.global_steps = 0
        self._load_checkpoint()
        state = dict(step=0, updates=0, active_groups=0)
        if self.global_steps:
            state = json.loads((out / "progress.json").read_bytes())
            if state["step"] != self.global_steps:
                raise ValueError("Checkpoint and progress disagree")

        while self.global_steps < self.total_training_steps:
            # A restored StatefulDataLoader at the end of an epoch may first
            # yield an empty iterator. Its next iterator starts the new epoch.
            before = self.global_steps
            for batch in self.train_dataloader:
                start = time.perf_counter()
                self.global_steps += 1
                step = self.global_steps
                ids = [expected[int(i)] for i in batch["index"]]
                if len(set(ids)) != args.tasks_per_batch:
                    raise ValueError("Duplicate or missing task in batch")
                items = collect(self.async_rollout_manager, self.tokenizer, eos, fixed, env,
                                [episodes[i] for i in ids], args, step)
                adv, metrics = group_info(items, len(ids), args.group_size)
                metrics["rollout_seconds"] = time.perf_counter() - start
                for item in items:
                    item["advantage"] = adv.get(item["index"])
                save_rollouts(out / "rollouts" / f"{step:06d}.jsonl", items)
                if adv and not args.sample_only:
                    data = pack(items, adv, args.gpus, pad_id, args.temperature)
                    metrics["actor_rows"] = len(data)
                    metrics["actor"] = update(self, data)
                    state["updates"] += args.updates
                state["step"] = step
                state["active_groups"] += metrics["active_groups"]
                metrics.update(step=step, updates=state["updates"],
                               seconds=time.perf_counter() - start)
                atomic_json(out / "metrics" / f"{step:06d}.json", metrics)
                print(json.dumps(metrics, ensure_ascii=False), flush=True)
                last = step == self.total_training_steps
                if last or (not args.sample_only and step % args.save_every == 0):
                    self.commit(out, state, args.sample_only)
                if last:
                    if not args.sample_only and state["updates"] == 0:
                        print("WARNING: no optimizer update. Check group_counts, fixed_errors and truncations.")
                    return
            if self.global_steps == before:
                if getattr(self, "_empty_epoch", False):
                    raise RuntimeError("Empty training loader")
                self._empty_epoch = True
            else:
                self._empty_epoch = False
