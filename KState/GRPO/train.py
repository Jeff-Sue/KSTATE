"""KState launch/configuration for the pinned verl release."""
import fcntl
import json
import math
from pathlib import Path

from KState.GRPO.common import atomic_json, sha256, user_for
from .prepare import parser as data_parser, prepare


def parser():
    p = data_parser()
    p.add_argument("--mode", choices=("lora", "full"), default="lora")
    p.add_argument("--config", type=Path, default=Path("Model/config.local.json"))
    p.add_argument("--user-model", default="gpt-6.1-sol")
    p.add_argument("--pre-url", default="http://127.0.0.1:8011/v1")
    p.add_argument("--post-url", default="http://127.0.0.1:8012/v1")
    p.add_argument("--gpus", type=int, default=6)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--retries", type=int, default=1)
    p.add_argument("--max-length", type=int, default=16384)
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--updates", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--lr", type=float)
    p.add_argument("--kl-coef", type=float, default=0.02)
    p.add_argument("--turn-weight", type=float, default=0.1)
    p.add_argument("--progress-weight", type=float, default=0.2)
    p.add_argument("--discount", type=float, default=0.9)
    p.add_argument("--gpu-memory", type=float, default=0.45)
    p.add_argument("--sample-only", action="store_true")
    return p


def validate(a):
    if a.lr is None:
        a.lr = 5e-6 if a.mode == "lora" else 5e-7
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, value.expanduser().resolve())
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Nonfinite {key}")
    if (min(a.gpus, a.concurrency, a.epochs, a.save_every, a.updates, a.max_new_tokens) < 1
            or a.max_new_tokens >= a.max_length or a.retries < 0
            or a.tasks_per_batch * a.group_size < a.gpus
            or (a.max_steps is not None and a.max_steps < 1)):
        raise ValueError("Check counts, generation limits and TASKS * GROUP >= actor GPU count")
    if (min(a.temperature, a.lr) <= 0 or min(a.kl_coef, a.turn_weight, a.progress_weight) < 0
            or a.turn_weight + a.progress_weight >= 1 or not 0 <= a.discount <= 1
            or not 0 < a.gpu_memory < 1 or a.pre_url == a.post_url):
        raise ValueError("Check optimization, reward parameters and vLLM settings")


def options(a):
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}


def configure(a, data, state=None):
    import verl
    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf, open_dict
    from verl.utils.config import omega_conf_to_dataclass, validate_config

    if verl.__version__ != "0.6.1":
        raise RuntimeError(f"Expected verl 0.6.1, found {verl.__version__}")
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        cfg = compose(config_name="ppo_trainer")
    with open_dict(cfg):
        cfg.kstate = options(a)
        cfg.ray_kwargs.ray_init.address = "local"
        cfg.ray_kwargs.ray_init.include_dashboard = False
    cfg.algorithm.adv_estimator = "grpo"
    cfg.critic.enable = False
    cfg.data.train_files = [str(a.output_dir / "train.parquet")]
    # RayPPOTrainer constructs a val loader even with validation disabled.
    # External dev/test evaluation uses the same evaluator as the PyTorch run.
    cfg.data.val_files = cfg.data.train_files
    cfg.data.train_batch_size = a.tasks_per_batch
    cfg.data.max_prompt_length = a.max_length - a.max_new_tokens
    cfg.data.max_response_length = a.max_new_tokens
    cfg.data.filter_overlong_prompts = False
    cfg.data.dataloader_num_workers = 0
    cfg.data.seed = a.seed
    cfg.data.shuffle = True
    ar = cfg.actor_rollout_ref
    with open_dict(ar):
        ar.kstate_seed = a.seed
    ar.model.path = str(a.ksc)
    ar.model.use_remove_padding = True
    ar.model.enable_gradient_checkpointing = True
    ar.model.lora_rank = 16 if a.mode == "lora" else 0
    ar.model.lora_alpha = 32
    ar.model.target_modules = "all-linear"
    ar.actor.strategy = "fsdp2"
    ar.actor.fsdp_config.strategy = "fsdp2"
    ar.ref.fsdp_config.strategy = "fsdp2"
    ar.actor.optim.lr = a.lr
    ar.actor.optim.weight_decay = 0.0
    ar.actor.use_dynamic_bsz = True
    ar.actor.ppo_mini_batch_size = a.tasks_per_batch
    ar.actor.ppo_micro_batch_size_per_gpu = 1
    # Max padded width can exceed the longest individual (prompt + output).
    ar.actor.ppo_max_token_len_per_gpu = a.max_length + a.max_new_tokens
    ar.actor.ppo_epochs = a.updates
    ar.actor.entropy_from_logits_with_chunking = True
    ar.actor.use_torch_compile = False
    ar.actor.loss_agg_mode = "seq-mean-token-sum"
    ar.actor.use_kl_loss = a.kl_coef > 0
    ar.actor.kl_loss_coef = a.kl_coef
    ar.actor.kl_loss_type = "low_var_kl"
    ar.actor.clip_ratio_c = 1e9  # ordinary PPO clipping within verl's log-ratio clamp
    ar.ref.log_prob_micro_batch_size_per_gpu = 1
    r = ar.rollout
    r.name, r.mode, r.n = "vllm", "async", a.group_size
    r.temperature, r.top_p, r.top_k = a.temperature, 1.0, -1
    r.tensor_model_parallel_size = 1
    r.max_num_batched_tokens = a.max_length
    r.max_num_seqs = a.concurrency
    r.log_prob_micro_batch_size_per_gpu = 1
    r.load_format = "auto"
    r.layered_summon = a.mode == "lora"  # Keep the frozen vLLM base across sleep cycles.
    r.gpu_memory_utilization = a.gpu_memory
    r.enforce_eager = True
    r.agent.num_workers = 1
    ar.nccl_timeout = 3600
    t = cfg.trainer
    t.project_name, t.experiment_name = "KState", f"grpo_verl_{a.mode}"
    t.logger = ["console"]
    t.val_before_train = False
    t.n_gpus_per_node, t.total_epochs = a.gpus, a.epochs
    total = len(data["train_ids"]) // a.tasks_per_batch * a.epochs
    t.total_training_steps = min(total, a.max_steps or total)
    t.default_local_dir = str(a.output_dir)
    t.resume_mode = "disable"
    if state and not a.sample_only:
        step = state["step"]
        folder = a.output_dir / f"global_step_{step}"
        if not (folder / "data.pt").is_file() or not (folder / "actor/kstate_export.json").is_file():
            raise ValueError(f"Missing checkpoint files: {folder}")
        t.resume_mode, t.resume_from_path = "resume_path", str(folder)
    OmegaConf.resolve(cfg)
    validate_config(cfg, use_reference_policy=ar.actor.use_kl_loss, use_critic=False)
    from verl.workers.config import HFModelConfig
    OmegaConf.merge(OmegaConf.structured(HFModelConfig), ar.model)
    omega_conf_to_dataclass(ar.actor)
    omega_conf_to_dataclass(r)
    return cfg


def run(a):
    from .fixed import FixedPolicies

    data = prepare(a)
    for path in (a.ksc, a.pre_merged, a.post_merged):
        window = json.loads((path / "config.json").read_bytes()).get("max_position_embeddings")
        if window and a.max_length > window:
            raise ValueError(f"MAX_LENGTH exceeds {path} context window ({window})")
    user_for(a)
    state_file = a.output_dir / "progress.json"
    state = json.loads(state_file.read_bytes()) if state_file.exists() else None
    config = configure(a, data, state)
    if a.dry_run:
        print("Data, model paths, simulator settings and verl configuration OK. No API calls.")
        return
    directory = Path(__file__).parent
    spec = dict(args=options(a), data=sha256(a.output_dir / "manifest.json"),
                source={p.name: sha256(p) for p in directory.glob("*.py")
                        if not p.name.startswith("test_")})
    spec_path = a.output_dir / "settings.json"
    if spec_path.exists() and json.loads(spec_path.read_bytes()) != spec:
        raise ValueError("Training settings or source changed. Set a new OUT directory.")
    if state and state["step"] >= config.trainer.total_training_steps:
        print(f"Already complete: {state_file}")
        return
    fixed = FixedPolicies(a.pre_merged, a.post_merged, a.pre_url, a.post_url,
                          a.max_length, a.max_new_tokens)
    fixed.check()
    atomic_json(spec_path, spec)
    import ray
    from verl.trainer.main_ppo import run_ppo
    from .trainer import KStateRunner

    run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(KStateRunner))


def main(argv=None):
    args = parser().parse_args(argv)
    validate(args)
    if args.dry_run:
        return run(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
