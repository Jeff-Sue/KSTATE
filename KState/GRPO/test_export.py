"""No network or SFT weights required."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from KState.GRPO_verl import export


class ExportTest(unittest.TestCase):
    def setUp(self):
        sandbox = TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        base = Path(sandbox.name)
        self.ksc = base / "sft"
        self.actor = base / "global_step_1" / "actor"
        self.actor.mkdir(parents=True)
        self.out = base / "exported"
        self.meta = dict(ksc=str(self.ksc), lora_rank=2, lora_alpha=4, target_modules=["q_proj", "v_proj"])
        self.marker = self.actor / "kstate_export.json"
        self.marker.write_text(json.dumps(self.meta))

    def test_reject_wrong_backbone_mode_and_output(self):
        with self.assertRaisesRegex(ValueError, "KSC"):
            export.export(self.actor, self.ksc.parent, "lora", self.out)
        with self.assertRaisesRegex(ValueError, "Mode"):
            export.export(self.actor, self.ksc, "full", self.out)
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            export.export(self.actor, self.ksc, "lora", self.out)

    def test_failed_full_merge_does_not_publish(self):
        self.marker.write_text(json.dumps(dict(self.meta, lora_rank=0)))
        with patch.object(export.subprocess, "run") as execute:
            with self.assertRaises(FileNotFoundError):
                export.export(self.actor, self.ksc, "full", self.out)
        self.assertEqual(execute.call_args.args[0][1:6], ["-m", "verl.model_merger", "merge", "--backend", "fsdp"])
        self.assertTrue(execute.call_args.kwargs["check"])
        self.assertFalse(self.out.exists())

    def tiny_model(self):
        if not all(find_spec(p) for p in ("torch", "transformers", "peft", "tokenizers")):
            self.skipTest("needs torch, transformers, peft and tokenizers")
        from tokenizers import Tokenizer, models
        from transformers import Qwen3Config, Qwen3ForCausalLM, PreTrainedTokenizerFast

        cfg = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                          max_position_embeddings=64, sliding_window=None, bos_token_id=1, eos_token_id=2)
        model = Qwen3ForCausalLM(cfg)
        model.save_pretrained(self.ksc)
        tok = Tokenizer(models.WordLevel({"[UNK]": 0, "[BOS]": 1, "[EOS]": 2}, unk_token="[UNK]"))
        PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", bos_token="[BOS]",
                                eos_token="[EOS]").save_pretrained(self.ksc)
        return model

    def test_native_lora_and_shard_recovery(self):
        base = self.tiny_model()
        import torch
        from peft import get_peft_model, LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer

        peft = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4,
                                              target_modules=self.meta["target_modules"]))
        for name, param in peft.named_parameters():
            if "lora_" in name:
                param.detach().fill_(0.25)
        adapter = self.actor / "lora_adapter"
        peft.save_pretrained(adapter, save_embedding_layers=False)
        expected = peft.merge_and_unload().to(torch.bfloat16).state_dict()
        exported = export.export(self.actor, self.ksc, "lora", self.out)
        self.assertEqual(export.export(self.actor, self.ksc, "lora", self.out), exported)
        self.assertEqual(AutoTokenizer.from_pretrained(exported, local_files_only=True).eos_token_id, 2)
        merged = AutoModelForCausalLM.from_pretrained(exported, local_files_only=True, torch_dtype=torch.bfloat16)
        torch.testing.assert_close(merged.state_dict(), expected, rtol=0, atol=0)

        missing = self.actor / "backup"
        adapter.rename(missing)

        def recover(checkpoint, target):
            import shutil
            self.assertEqual(checkpoint, self.actor.resolve())
            shutil.copytree(missing, target / "lora_adapter")
            (target / "lora_adapter" / "adapter_config.json").write_text('{"lora_alpha": 0}')

        with patch.object(export, "merge_fsdp", side_effect=recover):
            rebuilt = export.export(self.actor, self.ksc, "lora", self.out.parent / "recovered")
        merged = AutoModelForCausalLM.from_pretrained(rebuilt, local_files_only=True, torch_dtype=torch.bfloat16)
        torch.testing.assert_close(merged.state_dict(), expected, rtol=0, atol=0)

    def write_six_shards(self, model):
        # Exercise the 1D FSDP2 layout on CPU, including uneven and empty LoRA shards.
        import torch
        from torch.distributed.tensor import DTensor, Shard, DeviceMesh
        from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
        from transformers import AutoTokenizer

        (self.actor / "fsdp_config.json").write_text('{"FSDP_version": 2, "world_size": 6}')
        hf = self.actor / "huggingface"
        model.config.save_pretrained(hf)
        AutoTokenizer.from_pretrained(self.ksc, local_files_only=True).save_pretrained(hf)
        with patch("torch.distributed.device_mesh.get_rank", return_value=0):
            mesh = DeviceMesh("cpu", list(range(6)), mesh_dim_names=("fsdp",), _init_backend=False)
        for rank in range(6):
            shard = {}
            for name, weight in model.state_dict().items():
                dim = next((d for d, n in enumerate(weight.shape) if n % 6 == 0), 0)
                size = weight.shape[dim]
                chunk = (size + 5) // 6
                start = min(size, rank * chunk)
                part = weight.narrow(dim, start, min(chunk, size - start)).clone()
                info = TensorMeta(weight.shape, weight.stride(), weight.dtype)
                spec = DTensorSpec(mesh, (Shard(dim),), info)
                shard[name] = DTensor(part, spec, requires_grad=False)
            torch.save(shard, self.actor / f"model_world_size_6_rank_{rank}.pt")

    @unittest.skipUnless(find_spec("verl"), "requires verl")
    def test_real_full_merger(self):
        base = self.tiny_model()
        import torch
        from transformers import AutoModelForCausalLM

        self.marker.write_text(json.dumps(dict(self.meta, lora_rank=0)))
        self.write_six_shards(base)
        exported = export.export(self.actor, self.ksc, "full", self.out)
        merged = AutoModelForCausalLM.from_pretrained(exported, local_files_only=True, torch_dtype=torch.bfloat16)
        torch.testing.assert_close(merged.state_dict(), base.to(torch.bfloat16).state_dict(), rtol=0, atol=0)

    @unittest.skipUnless(find_spec("verl"), "requires verl")
    def test_recover_real_lora_shards(self):
        base = self.tiny_model()
        import torch
        from transformers import AutoModelForCausalLM
        from peft import get_peft_model, LoraConfig

        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4,
                                               target_modules=self.meta["target_modules"]))
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.detach().fill_(0.25)
        self.write_six_shards(model)
        expected = model.merge_and_unload().to(torch.bfloat16).state_dict()
        exported = export.export(self.actor, self.ksc, "lora", self.out)
        merged = AutoModelForCausalLM.from_pretrained(exported, local_files_only=True, torch_dtype=torch.bfloat16)
        torch.testing.assert_close(merged.state_dict(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
