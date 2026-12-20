"""Exercise the actual KWorld dialogue with deterministic token responses."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from KState.GRPO.common import atomic_json, sha256
from KState.GRPO.environment import load_tasks
from KState.GRPO.train import group_info
from KState.GRPO_verl.rollout import Dialogue, collect, sample


class RolloutTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        episodes, init, corpus = root / "train.json", root / "init.json", root / "corpus.json"
        cases = {key: "Grant " + key for key in "abcde"}
        self.row = dict(episode_id="example", question="Can I claim?", scenario="Private profile",
                        golden_id="b", response="Yes", evidence=["Hidden evidence"])
        atomic_json(episodes, [self.row])
        atomic_json(corpus, cases)
        entry = dict(episode_id="example", question=self.row["question"], query="Grant",
                     cases=[dict(id=i, score=1.) for i in cases])
        atomic_json(init, dict(protocol="frozen_query_initialization_v1", top_k=5,
                               episodes_sha256=sha256(episodes), corpus_sha256=sha256(corpus),
                               records=[entry]))
        _, self.env = load_tasks(episodes, init, corpus, training=True, negative_weight=.25)
        self.args = SimpleNamespace(max_length=16, max_new_tokens=4, max_turns=2,
                                    temperature=.7, user_model="sim", turn_weight=.1,
                                    progress_weight=.2, discount=.9, retries=1, concurrency=2,
                                    seed=3, group_size=2)
        self.tokenizer = Mock()
        self.tokenizer.apply_chat_template.return_value = "template"
        self.tokenizer.encode.return_value = [11, 12, 13]
        build = dict(groups=[], case_links=[dict(case_id=i, parent_id="root", label=i) for i in cases])
        mapping = dict(node_id="case:b", outside=None)
        self.tokenizer.decode.side_effect = lambda ids, **kw: json.dumps({5: build, 6: mapping}.get(ids[0]))
        self.server = Mock(side_effect=[[5, 0], [6, 0], [6, 0]])
        self.fixed = Mock(side_effect=[
            (json.dumps(dict(label="clarify", information=dict(node_id="case:b", dimension="age"),
                             response="How old are you?")), {}),
            (json.dumps(dict(mode="refine", query="Grant", negative_slots=[],
                             feedback_status=[dict(reply_index=2, status="answered", fact_quote="22")])), {}),
            (json.dumps(dict(label="recommend", information={}, response="Yes")), {})])
        self.user = Mock(config=SimpleNamespace(api_key=""), return_value=dict(response="22"))

    def make(self, seed):
        return Dialogue(self.tokenizer, {0}, threading.Lock(), self.server,
                        self.fixed, self.args, seed)

    def one(self):
        return sample(0, self.row, 23, self.env, self.args, self.make, lambda _: self.user)

    def test_multiturn_ksc_only(self):
        result = self.one()
        self.assertEqual(result["reward"]["task"], 1)
        self.assertEqual([c["role"] for c in result["calls"]], ["build", "map", "map"])
        self.assertEqual(self.fixed.call_count, 3)
        self.assertEqual([c.args[1]["seed"] for c in self.server.call_args_list], [23, 24, 25])
        self.assertNotIn("Private profile", str(self.tokenizer.apply_chat_template.call_args_list))
        self.assertNotIn("Hidden evidence", str(self.tokenizer.apply_chat_template.call_args_list))

    def test_repairs_and_truncation(self):
        self.server.side_effect = [[1, 2, 3, 4, 0]] * 3
        result = self.one()
        self.assertEqual(result["reward"]["total"], -1)
        self.assertEqual(result["truncations"], 3)
        self.assertEqual(result["calls"][0]["output_ids"], [1, 2, 3, 4])
        self.assertTrue(result["calls"][1]["repair"])

    def test_invalid_fixed_policy_excludes_group(self):
        self.fixed.side_effect = [("bad", {})] * 3
        bad = self.one()
        self.assertIsNone(bad["reward"])
        adv, metrics = group_info([bad, dict(bad, index=1)], 1, 2)
        self.assertFalse(adv)
        self.assertEqual(metrics["group_counts"]["excluded_fixed_error"], 1)

    def test_one_complete_trainer_batch(self):
        from verl import DataProto
        import torch
        from KState.GRPO_verl.trainer import DialogueTrainer
        from KState.GRPO_verl.train import parser, validate, configure

        class Loader:
            def __iter__(self):
                yield {"index": [0]}

            def state_dict(self):
                return {"cursor": 1}

        root = self.root
        atomic_json(root / "fake.json", {"base_url": "http://127.0.0.1:1", "api_key": "test"})
        args = parser().parse_args([
            "--ksc", str(root), "--pre-merged", "pre", "--post-merged", "post",
            "--episodes", str(root / "train.json"), "--initialization", str(root / "init.json"),
            "--corpus", str(root / "corpus.json"), "--output-dir", str(root),
            "--config", str(root / "fake.json"), "--max-turns", "1", "--gpus", "2",
            "--tasks-per-batch", "1", "--group-size", "2", "--seed", "5"])
        validate(args)
        data = {"train_ids": ["example"]}
        atomic_json(root / "manifest.json", data)
        trainer = object.__new__(DialogueTrainer)
        trainer.config = configure(args, data)
        trainer.total_training_steps = 1
        trainer.train_dataset = [self.row]
        trainer.train_dataloader = Loader()
        trainer.use_reference_policy = trainer.ref_in_actor = True
        trainer.use_critic = False
        self.tokenizer.eos_token_id, self.tokenizer.pad_token_id = 0, 0
        trainer.tokenizer = self.tokenizer
        trainer.async_rollout_manager = Mock(server_handles=[Mock()])
        actor = trainer.actor_rollout_wg = Mock()
        def probs(batch, key):
            return DataProto.from_dict({key: torch.zeros_like(batch.batch["advantages"])})
        actor.compute_log_prob.side_effect = lambda d: probs(d, "old_log_probs")
        actor.compute_ref_log_prob.side_effect = lambda d: probs(d, "ref_log_prob")
        actor.update_actor.return_value.meta_info = {"metrics": {"actor/grad_norm": [1.]}}
        actor.save_checkpoint.side_effect = lambda path, *a, **kw: Path(path).mkdir(parents=True)

        # First trajectory succeeds. Second trajectory exhausts three KSC repairs.
        def generate(ids, params):
            return [{5: 5, 6: 6}.get(params["seed"], 8), 0]

        fixed = Mock(return_value=(json.dumps(dict(label="recommend", information={}, response="Yes")), {}))
        with (patch("KState.GRPO_verl.trainer.FixedPolicies", return_value=fixed),
              patch("KState.GRPO_verl.rollout.TokenServers", return_value=generate)):
            trainer.fit()
        actor.update_actor.assert_called_once()
        batch = actor.update_actor.call_args.args[0]
        self.assertEqual(len(batch), 6)  # five actions padded to two equal DP shards
        self.assertEqual(json.loads((root / "progress.json").read_bytes()),
                         dict(step=1, updates=2, active_groups=1))
        self.assertTrue((root / "global_step_1/actor/kstate_export.json").is_file())

    def test_collect_seed_isolation_and_sleep_on_error(self):
        manager = Mock(server_handles=[Mock(), Mock()])
        with patch("KState.GRPO_verl.rollout.sample", side_effect=lambda i, row, seed, *a: (i, seed)):
            data = collect(manager, self.tokenizer, {0}, self.fixed, self.env, [self.row], self.args, 2)
            self.assertEqual(data, [(0, 20003), (1, 30003)])
        with patch("KState.GRPO_verl.rollout.sample", side_effect=RuntimeError("API unavailable")):
            with self.assertRaisesRegex(RuntimeError, "API unavailable"):
                collect(manager, self.tokenizer, {0}, self.fixed, self.env, [self.row], self.args, 3)
        self.assertEqual(manager.wake_up.call_count, 2)
        self.assertEqual(manager.sleep.call_count, 2)
