# OR-ShARC 运行步骤

## 0. 设置通用变量

```bash
cd /share/home/zzf/HUAWEI
conda activate kstate

export GPUS=0,1,2,3,4,5,6,7
export API_MODEL=gpt-6.1-sol
export SEED=42 SPLIT_SEED=4
export TRAIN_N=2000 DEV_N=200 TEST_N=500
export WORKERS=8 TEACHER_TURNS=10 TURNS=10

export EP="Datasets/OR-ShARC/data/episode"
export INIT="artifacts/initialization"
export TEACHER="artifacts/train_kstate_teacher"
export DATA="artifacts/sft/teacher"
export BASE=$(python -c 'import json, pathlib; print(pathlib.Path(json.load(open("Model/config.json"))["sft"]["model_name_or_path"]).expanduser().resolve())')
export SFT_OUT=artifacts/sft/checkpoints
export MERGED=artifacts/sft/merged
export KSC="$MERGED/ksc"
export PRE="$MERGED/pre_policy"
export POST="$MERGED/post_policy"

export MODE=lora
export OUT="artifacts/grpo/${MODE}"
export GRPO_KSC=artifacts/grpo/lora/export/ksc-400
export EVAL="artifacts/eval"
```

## 1. 准备数据

生成 2,000 条训练、200 条验证、500 条测试任务。已有同一批数据时跳过生成。

```bash
python Datasets/OR-ShARC/data/data_preprocessing.py \
  --model "$API_MODEL" --limit "$TRAIN_N" "$DEV_N" "$TEST_N" \
  --seed "$SEED" --batch-size 8 --workers "$WORKERS" --output-dir "$EP"
```

固定三个集合的首轮 Top-5 检索。

```bash
mkdir -p "$INIT"
for split in test; do
  [ -f "$INIT/${split}_top5.json" ] && continue
  python -m KWorld.query_initialization \
    --episodes "$EP/$split.json" --model "$API_MODEL" \
    --top-k 5 --workers "$WORKERS" --output "$INIT/${split}_top5.json" || break
done
```

## 2. SFT

### 2.1 采集教师轨迹并导出

```bash
python -m KWorld.run --agent kstate \
  --episodes "$EP/train.json" --initialization "$INIT/train_top5.json" \
  --model "$API_MODEL" --ksc-model "$API_MODEL" --user-model "$API_MODEL" \
  --limit "$TRAIN_N" --max-turns "$TEACHER_TURNS" --workers "$WORKERS" \
  --output-dir "$TEACHER"

python -m KState.SFT.export --teacher-run "$TEACHER" --output-dir "$DATA" \
  --dev-fraction 0.1 --test-fraction 0.1 --seed "$SPLIT_SEED"
```

确认内部划分为 1,600／200／200。SFT 和 GRPO 共用其中的 1,600 个训练任务。

### 2.2 训练并合并三个 LoRA

```bash
for role in ksc pre_policy post_policy; do
  python -m KState.SFT.train --role "$role" --devices "$GPUS" \
    --data-dir "$DATA" --output-dir "$SFT_OUT/${role}_$SFT_TAG" \
    --batch-size 4 --eval-batch-size 4 --grad-accum 1 || break
done

mkdir -p "$MERGED"
for role in ksc pre_policy post_policy; do
  llamafactory-cli export --model_name_or_path "$BASE" \
    --adapter_name_or_path "$SFT_OUT/${role}_$SFT_TAG" \
    --template qwen3 --finetuning_type lora \
    --export_dir "$MERGED/${role}_$SFT_TAG" --export_size 2 --export_device cpu || break
done
```

### 2.3 评测 SFT

```bash
conda activate kstate-verl

evaluate_merged() {
  local model="$1" split="$2" dest="$EVAL/${3}_${2}"
  local n="$TEST_N"
  [ "$split" = dev ] && n="$DEV_N"
  CUDA_VISIBLE_DEVICES="$GPUS" python -m torch.distributed.run \
    --standalone --nproc-per-node=8 --module KState.GRPO.evaluate \
    --ksc "$model" --pre-merged "$PRE" --post-merged "$POST" \
    --user-model "$API_MODEL" --max-turns "$TURNS" --seed "$SEED" --limit "$n" \
    --episodes "$EP/$split.json" --initialization "$INIT/${split}_top5.json" \
    --output-dir "$dest" || return 1
  python KWorld/Evaluation/analyze.py --runs "$dest" --output-dir "$dest/report" --no-plots
}

evaluate_merged "$KSC" dev sft
evaluate_merged "$KSC" test sft
```

## 3. GRPO

### 3.1 检查数据并启动固定策略

终端 A 执行检查。

```bash
conda activate kstate-verl
bash KState/GRPO/run.sh check
```

终端 B 先执行第 0 步，再启动服务并保持运行。

```bash
conda activate kstate-verl
bash KState/GRPO/run.sh serve
```

### 3.2 训练并导出

回到终端 A。

```bash
bash KState/GRPO/run.sh sample
bash KState/GRPO/run.sh smoke
cat "$OUT/smoke/progress.json"
```

确认 `updates > 0` 后正式训练。

```bash
bash KState/GRPO/run.sh train
ls -d "$OUT"/train/global_step_*
```

终端 B 按 `Ctrl+C` 停止服务。终端 A 在 dev 上评测并导出选定批次，以下以第 400 批为例。

```bash
export STEP=400
bash KState/GRPO/run.sh dev
bash KState/GRPO/run.sh export
export GRPO_KSC="$OUT/export/ksc-$STEP"
```

### 3.3 评测 GRPO 并查看结果

在执行过 2.3 的终端中运行。

```bash
evaluate_merged "$GRPO_KSC" test grpo
cat "$EVAL/sft_test/report/main_results.csv"
cat "$EVAL/grpo_test/report/main_results.csv"
```
