"""Convert one completed verl actor checkpoint to a standalone KSC for evaluation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def merge_fsdp(checkpoint, target):
    subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                    "--local_dir", str(checkpoint), "--target_dir", str(target)],
                   stdout=sys.stderr, check=True)


def merge_lora(checkpoint, ksc, metadata, target):
    import torch
    from peft import (LoraConfig, get_peft_model, get_peft_model_state_dict,
                      set_peft_model_state_dict)
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # verl 0.6.1 may log an adapter-save failure and still commit the FSDP shards.
    # Its shard converter also writes lora_alpha=0. Always use the training settings.
    if metadata["lora_alpha"] <= 0:
        raise ValueError("Missing positive training lora_alpha")
    cfg = LoraConfig(task_type="CAUSAL_LM", r=metadata["lora_rank"],
                     lora_alpha=metadata["lora_alpha"], target_modules=metadata["target_modules"],
                     bias="none")
    base = AutoModelForCausalLM.from_pretrained(ksc, local_files_only=True, torch_dtype=torch.float32,
                                                low_cpu_mem_usage=True)
    model = get_peft_model(base, cfg)
    expected = get_peft_model_state_dict(model, save_embedding_layers=False)

    def read_adapter(path):
        weights = load_file(path / "lora_adapter" / "adapter_model.safetensors")
        if not expected or weights.keys() != expected.keys():
            raise ValueError(f"Incomplete or incompatible LoRA keys under {path}")
        return weights

    from safetensors import SafetensorError
    try:
        weights = read_adapter(checkpoint)
    except (FileNotFoundError, SafetensorError, ValueError) as error:
        print(f"Rebuilding adapter from FSDP shards: {error}", file=sys.stderr)
        recovered = target.parent / "recovered"
        merge_fsdp(checkpoint, recovered)
        weights = read_adapter(recovered)

    loaded = set_peft_model_state_dict(model, weights)
    if loaded.unexpected_keys or any("lora_" in key for key in loaded.missing_keys):
        raise ValueError("Failed to load all LoRA parameters")
    merged = model.merge_and_unload(safe_merge=True).to(torch.bfloat16)
    merged.save_pretrained(target, safe_serialization=True, max_shard_size="4GB")
    AutoTokenizer.from_pretrained(ksc, local_files_only=True).save_pretrained(target)


def validate_model(folder):
    if (folder / "lora_adapter").exists() or (folder / "adapter_config.json").exists():
        raise ValueError("Expected a standalone model. Verify --mode and checkpoint.")
    required = ["config.json", "tokenizer_config.json"]
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_bytes())["weight_map"].values())
        if not shards:
            raise ValueError(f"Empty model index at {index}")
        required.extend(shards)
    else:
        required.append("model.safetensors")
    for name in required:
        if not (folder / name).is_file() or not (folder / name).stat().st_size:
            raise FileNotFoundError(f"Missing or empty {folder / name}")


def export(checkpoint, ksc, mode, output_dir):
    checkpoint, ksc, output_dir = (Path(p).expanduser().resolve() for p in (checkpoint, ksc, output_dir))
    marker = checkpoint / "kstate_export.json"
    metadata = json.loads(marker.read_bytes())
    if Path(metadata["ksc"]).resolve() != ksc:
        raise ValueError("The KSC path differs from the training checkpoint")
    if mode != ("lora" if metadata["lora_rank"] > 0 else "full"):
        raise ValueError("Mode differs from the training checkpoint")

    source = dict(checkpoint=str(checkpoint), saved_ns=marker.stat().st_mtime_ns, settings=metadata)
    if output_dir.exists():
        done = output_dir / "complete.json"
        if not done.is_file() or json.loads(done.read_bytes()) != source:
            raise FileExistsError(f"Use a new --output-dir: {output_dir}")
        validate_model(output_dir)
        return output_dir

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as scratch:
        target = Path(scratch) / "model"
        if mode == "lora":
            merge_lora(checkpoint, ksc, metadata, target)
        else:
            merge_fsdp(checkpoint, target)
        validate_model(target)
        (target / "complete.json").write_text(json.dumps(source, ensure_ascii=False, indent=2) + "\n")
        target.rename(output_dir)
    return output_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="global_step_N/actor")
    parser.add_argument("--ksc", type=Path, required=True)
    parser.add_argument("--mode", choices=["lora", "full"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    print(export(**vars(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
