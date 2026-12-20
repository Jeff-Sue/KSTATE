"""Offline compatibility tests using the actual verl config, DataProto and losses."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss_vanilla, kl_penalty
from verl.utils.config import omega_conf_to_dataclass

from KState.GRPO.learner import token_terms
from KState.GRPO_verl.batch import pack, update
from KState.GRPO_verl.train import configure, parser, validate
from KState.GRPO_verl.trainer import DialogueWorker, DialogueTrainer, AsyncActorRolloutRefWorker


def settings(folder, *flags):
    argv = ["--ksc", str(folder), "--pre-merged", "pre", "--post-merged", "post",
            "--output-dir", str(folder)] + list(flags)
    args = parser().parse_args(argv)
    validate(args)
    return configure(args, dict(train_ids=list(range(160))))


def examples():
    def call(p, r):
        return dict(role="build" if p[0] == 1 else "map", prompt_ids=p, output_ids=r)
    return [dict(index=0, calls=[call([1, 2, 3], [7, 8]), call([2, 3], [9])]),
            dict(index=1, calls=[call([3], [10, 11, 12, 13])]),
            dict(index=2, calls=[])]


class VerlTest(unittest.TestCase):
    def test_compose_both_modes(self):
        for mode in ("lora", "full"):
            cfg = settings(".", "--mode", mode)
            ar = cfg.actor_rollout_ref
            self.assertEqual(cfg.algorithm.adv_estimator, "grpo")
            self.assertEqual(ar.actor.strategy, "fsdp2")
            self.assertEqual(ar.rollout.mode, "async")
            self.assertEqual(ar.rollout.name, "vllm")
            self.assertEqual(ar.rollout.n, 4)
            self.assertEqual(ar.model.lora_rank, 16 if mode == "lora" else 0)
            self.assertTrue(ar.rollout.log_prob_use_dynamic_bsz)
            self.assertTrue(ar.ref.log_prob_use_dynamic_bsz)
            self.assertEqual(cfg.trainer.total_training_steps, 40)
            self.assertEqual(ar.actor.loss_agg_mode, "seq-mean-token-sum")
            self.assertTrue(ar.actor.use_kl_loss)
            self.assertFalse(cfg.critic.enable)

    def test_loss_and_gradients_equal_dialogue_means(self):
        cfg = omega_conf_to_dataclass(settings(".").actor_rollout_ref.actor)
        for world in (1, 2, 6, 8):
            with self.subTest(world=world):
                data = pack(examples(), {0: 1.0, 1: -1.0}, world, 0, 0.7)
                self.assertIsInstance(data, DataProto)
                self.assertEqual(len(data) % world, 0)
                self.assertEqual(len(data.chunk(world)), world)
                t = data.batch
                self.assertEqual(t["response_mask"].sum().item(), len(data))
                self.assertEqual(t["response_mask"].bool().tolist(),
                                 t["attention_mask"][:, -4:].bool().tolist())
                for j, row in enumerate(t["attention_mask"]):
                    actual = t["position_ids"][j][row.bool()].tolist()
                    self.assertEqual(actual, list(range(len(actual))))
                # Use token IDs as indices into shared trainable log probabilities.
                # Repeated padding actions must not bias either value or derivative.
                logits = torch.linspace(-2.5, -1.5, 14, requires_grad=True)
                loss = 0
                for shard in data.chunk(world):
                    b = shard.batch
                    current = logits[b["responses"]]
                    old = torch.full_like(current, -1.8)
                    ref = torch.full_like(current, -1.7)
                    pg, _ = compute_policy_loss_vanilla(
                        old, current, b["advantages"], b["response_mask"], cfg.loss_agg_mode, cfg)
                    kld = agg_loss(kl_penalty(current, ref, cfg.kl_loss_type),
                                   b["response_mask"], cfg.loss_agg_mode)
                    loss += (pg + cfg.kl_loss_coef * kld) / world
                expected = 0
                for p, a in ((logits[7:10], 1.0), (logits[10:14], -1.0)):
                    terms = token_terms(p, torch.full_like(p, -1.8), torch.full_like(p, -1.7),
                                        a, 0.2, 0.02)
                    expected += terms[0].mean() / 2
                torch.testing.assert_close(loss, expected)
                torch.testing.assert_close(torch.autograd.grad(loss, logits)[0],
                                           torch.autograd.grad(expected, logits)[0])

    def test_old_and_reference_routing(self):
        for lora in (True, False):
            data = pack(examples(), {0: 1.0, 1: -1.0}, 6, 0, 0.7)
            actor, ref = Mock(), Mock()
            trainer = SimpleNamespace(actor_rollout_wg=actor, ref_policy_wg=ref,
                                      ref_in_actor=lora, use_reference_policy=True)
            old = torch.zeros_like(data.batch["response_mask"])
            actor.compute_log_prob.return_value = DataProto.from_dict({"old_log_probs": old})
            owner = actor if lora else ref
            owner.compute_ref_log_prob.return_value = DataProto.from_dict({"ref_log_prob": old - 1})
            actor.update_actor.return_value.meta_info = {"metrics": {"actor/grad_norm": [1, 3]}}
            self.assertEqual(update(trainer, data)["actor/grad_norm"], 2)
            self.assertTrue((data.batch["ref_log_prob"] == -1).all())
            self.assertEqual(ref.compute_ref_log_prob.called, not lora)
            actor.update_actor.assert_called_once()

    def test_local_minibatch_restored(self):
        config = omega_conf_to_dataclass(settings(".").actor_rollout_ref.actor)
        worker = object.__new__(DialogueWorker)
        worker.actor = SimpleNamespace(config=config)
        old = config.ppo_mini_batch_size
        def fake_step(data):
            self.assertEqual(config.ppo_mini_batch_size, 17)
            return DataProto(meta_info={"metrics": {"actor/pg_loss": [1., 2., 3., 4.]}})
        with patch.object(AsyncActorRolloutRefWorker, "update_actor", side_effect=fake_step):
            result = worker.update_actor(list(range(17)))
            self.assertEqual(result.meta_info["metrics"]["actor/pg_loss"], 5.)
        self.assertEqual(config.ppo_mini_batch_size, old)

    def test_tiny_qwen3_verl_cpu_update(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from verl.workers.actor.dp_actor import DataParallelPPOActor
        from peft import LoraConfig, get_peft_model

        for mode in ("full", "lora"):
            torch.manual_seed(42)
            data = pack(examples(), {0: 1., 1: -1.}, 1, 0, .7)
            cfg = settings(".", "--mode", mode).actor_rollout_ref.actor
            cfg.use_remove_padding = False  # CPU has no FlashAttention
            cfg.ppo_mini_batch_size = len(data)
            model = Qwen3ForCausalLM(Qwen3Config(
                vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                max_position_embeddings=64, sliding_window=None, bos_token_id=1, eos_token_id=2))
            if mode == "lora":
                model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=4,
                                                       lora_alpha=8, target_modules=["q_proj", "v_proj"]))
            old = {k: v.detach().clone() for k, v in model.named_parameters()}
            with (patch("torch.distributed.get_rank", return_value=0),
                  patch("verl.utils.torch_functional.FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE", False),
                  patch("verl.workers.actor.dp_actor.get_device_id", return_value="cpu"),
                  patch("verl.workers.actor.dp_actor.get_device_name", return_value="cpu")):
                actor = DataParallelPPOActor(omega_conf_to_dataclass(cfg), model,
                                             torch.optim.AdamW(model.parameters(), lr=.001))
                data.meta_info.update(micro_batch_size=1, max_token_len=20480, use_dynamic_bsz=True)
                lp, _ = actor.compute_log_prob(data, calculate_entropy=True)
                data.batch["old_log_probs"] = lp
                data.batch["ref_log_prob"] = lp.clone()
                metrics = actor.update_policy(data)
                self.assertEqual(len(metrics["actor/grad_norm"]), 2)
                self.assertGreater(min(metrics["actor/grad_norm"]), 0)
            changed = {k for k, v in model.named_parameters() if not torch.equal(old[k], v)}
            self.assertTrue(changed)
            if mode == "lora":
                self.assertTrue(all("lora_" in k for k in changed))

    def test_real_dataset_and_checkpoint_cursor(self):
        from tokenizers import Tokenizer, models
        from transformers import PreTrainedTokenizerFast
        from verl.trainer.ppo.ray_trainer import Role
        from KState.GRPO_verl.prepare import public_row, _write_parquet

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cfg = settings(folder)
            tok = PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(models.WordLevel({"?": 0, "~": 1}, unk_token="?")),
                unk_token="?", eos_token="~", pad_token="~",
                chat_template="{{ messages[0]['content'] }}")
            _write_parquet(folder / "train.parquet", [
                public_row(dict(question="?", episode_id=str(i)), i) for i in range(8)])
            def create():
                return DialogueTrainer(config=cfg, tokenizer=tok, resource_pool_manager=None,
                                       role_worker_mapping={Role.ActorRollout: None})
            trainer = create()
            iterator = iter(trainer.train_dataloader)
            first = list(next(iterator)["index"])
            trainer.global_steps = 1
            trainer.actor_rollout_wg = Mock()
            actor = folder / "global_step_1/actor"
            actor.mkdir(parents=True)
            trainer.commit(folder, dict(step=1, updates=2, active_groups=3), False)
            meta = json.loads((actor / "kstate_export.json").read_bytes())
            self.assertEqual(meta["lora_rank"], 16)
            expected = list(next(iterator)["index"])
            cfg.trainer.resume_mode = "resume_path"
            cfg.trainer.resume_from_path = str(actor.parent)
            restored = create()
            restored.actor_rollout_wg = Mock()
            restored._load_checkpoint()
            self.assertEqual(restored.global_steps, 1)
            self.assertEqual(list(next(iter(restored.train_dataloader))["index"]), expected)
            self.assertEqual(sorted(first + expected), list(range(8)))
