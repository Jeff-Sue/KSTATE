"""Offline checks for KWorld splits, data exposure and dataset reuse."""
import json
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from KState.GRPO.common import atomic_json, sha256
from KState.GRPO.train import select_tasks
from KState.GRPO_verl import prepare


class PrepareTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.output = root / "data"
        self.argv = ["--output-dir", str(self.output), "--tasks-per-batch", "3"]
        for role in ("ksc", "pre-merged", "post-merged"):
            folder = root / role
            folder.mkdir()
            atomic_json(folder / "config.json", dict(model_type="qwen3"))
            for name in ("tokenizer_config.json", "tokenizer.json", "model.safetensors"):
                (folder / name).write_text("{}")
            self.argv.extend(["--" + role, str(folder)])
        episodes, corpus, init = root / "train.json", root / "corpus.json", root / "init.json"
        self.tasks = [dict(episode_id=f"id{i}", question=f"Question {i}?", scenario="private",
                           golden_id="doc0", response="Yes", evidence=["secret"]) for i in range(10)]
        documents = {f"doc{i}": f"Document {i}" for i in range(5)}
        records = [dict(episode_id=e["episode_id"], question=e["question"], query="Document",
                        cases=[dict(id=k, score=1.0) for k in documents]) for e in self.tasks]
        atomic_json(episodes, self.tasks)
        atomic_json(corpus, documents)
        atomic_json(init, dict(protocol="frozen_query_initialization_v1", top_k=5, records=records,
                               episodes_sha256=sha256(episodes), corpus_sha256=sha256(corpus)))
        self.argv.extend(["--episodes", str(episodes), "--corpus", str(corpus), "--initialization", str(init)])
        self.stdout = StringIO()
        capture = redirect_stdout(self.stdout)
        capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)

    def args(self, *extra):
        return prepare.parser().parse_args(self.argv + list(extra))

    def test_dry_run_uses_original_split_and_reports_drop_last(self):
        args = self.args("--dry-run", "--split-seed", "7", "--seed", "9")
        with patch.object(prepare, "_write_parquet", side_effect=AssertionError):
            result = prepare.prepare(args)
        self.assertFalse(self.output.exists())
        self.assertEqual(result["train_ids"], [e["episode_id"] for e in select_tasks(self.tasks, args)])
        self.assertEqual(len(result["train_ids"]), 8)
        self.assertEqual(result["drop_last"], 2)
        self.assertIn("skip 2 tasks", self.stdout.getvalue())
        self.assertEqual(len(prepare.prepare(self.args("--dry-run", "--all-train"))["train_ids"]), 10)
        self.assertEqual(len(prepare.prepare(self.args("--dry-run", "--limit", "3"))["train_ids"]), 3)

    def test_bad_frozen_hash_and_empty_batch_rejected(self):
        with self.assertRaisesRegex(ValueError, "tasks-per-batch"):
            prepare.prepare(self.args("--dry-run", "--limit", "1"))
        args = self.args("--dry-run")
        args.corpus.write_text("{}")
        with self.assertRaisesRegex(ValueError, "corpus_sha256 mismatch"):
            prepare.prepare(args)

    def test_reuse_checks_files_and_settings(self):
        args = self.args()
        with patch.object(prepare, "_write_parquet", side_effect=atomic_json) as write:
            manifest = prepare.prepare(args)
            self.assertEqual(manifest, prepare.prepare(args))
            self.assertEqual(write.call_count, 1)
            with self.assertRaisesRegex(ValueError, "differ"):
                prepare.prepare(self.args("--group-size", "8"))
            (args.ksc / "tokenizer.json").write_text('{"new": true}')
            with self.assertRaisesRegex(ValueError, "differ"):
                prepare.prepare(args)
            (args.ksc / "tokenizer.json").write_text("{}")
            (self.output / "train.parquet").write_text("corrupt")
            with self.assertRaisesRegex(ValueError, "differ"):
                prepare.prepare(args)

    def test_public_fields_only(self):
        row = prepare.public_row(self.tasks[0], 3)
        self.assertEqual(row, dict(data_source="kstate", ability="kstate",
                                   prompt=[dict(role="user", content="Question 0?")],
                                   reward_model=dict(style="rule", ground_truth=""),
                                   extra_info=dict(index=3, episode_id="id0")))

    @unittest.skipUnless(find_spec("pyarrow"), "requires pyarrow")
    def test_real_parquet_has_one_public_row_per_selected_task(self):
        import pyarrow.parquet as pq

        args = self.args()
        prepare.main(self.argv)
        manifest = json.loads((self.output / "manifest.json").read_bytes())
        rows = pq.read_table(self.output / "train.parquet").to_pylist()
        expected = select_tasks(self.tasks, args)
        self.assertEqual(rows, [prepare.public_row(e, i) for i, e in enumerate(expected)])
        self.assertEqual([r["extra_info"]["episode_id"] for r in rows], manifest["train_ids"])
        self.assertEqual(len(set(manifest["train_ids"])), 8)


if __name__ == "__main__":
    unittest.main()
