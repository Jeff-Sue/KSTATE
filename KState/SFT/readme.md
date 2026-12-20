# KState SFT 从原始数据到端到端评测

本手册以单机 8 张 RTX PRO 5000 72GB、Qwen3-4B、KSC LoRA 为例。先用教师模型完成训练任务，再把每次有效调用转换为监督样本。训练后合并 LoRA，最后在独立的 OR-ShARC 任务上评测。

| 服务器已有内容 | 从哪里继续 |
| --- | --- |
| 只有项目代码和 OR-ShARC 原始数据 | 从第 1 步开始 |
| 已安装环境、配置模型并生成三份 episode | 第 4 步固定首轮检索 |
| 已有首轮检索 | 第 5 步采集教师轨迹 |
| 已有完整的 train_kstate_teacher_v1 | 第 6 步导出，跳过前面的 API 调用 |
| 已有 teacher_v1 下的 10 个文件 | 第 7 步检查和试跑 |
| 已有训练好的 KSC adapter | 第 9 步合并 |

所有命令都在项目根目录执行。以下 Bash 变量在同一个终端中使用，重新登录或跳步时先执行这一段。将 API 模型名换成服务端支持的名称。

```bash
cd /share/home/zzf/HUAWEI
API_MODEL=gpt-6.1-sol
EP=Datasets/OR-ShARC/data/episode_v3
INIT=artifacts/initialization_v3
TEACHER=artifacts/train_kstate_teacher_v3
DATA=artifacts/sft/teacher_v3
OUT=artifacts/sft/checkpoints
MERGED=artifacts/sft/merged
MERGED_KSC="$MERGED/ksc_v3"
MERGED_PRE="$MERGED/pre_policy_v3"
MERGED_POST="$MERGED/post_policy_v3"
GPUS=0,1,2,3,4,5,6,7
```

## 1. 准备服务器环境

在分配到八张卡的计算节点运行。已有 kstate 环境时跳过创建。若当前 PyTorch 已支持 sm_120，保留现有兼容版本即可。

```bash
nvidia-smi
conda create -n kstate python=3.11 -y
conda activate kstate
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r KState/SFT/requirements.txt \
  huggingface-hub==0.36.0 numpy==1.26.4 pyarrow==19.0.1
python -m pip check
python - <<'PY'
import torch, transformers, datasets, pyarrow
print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())
assert torch.cuda.device_count() == 8, '请核对分配的 GPU 数量'
for i in range(8):
    x = torch.randn(512, 512, device=f'cuda:{i}', dtype=torch.bfloat16)
    y = x @ x
    torch.cuda.synchronize(i)
    print(i, torch.cuda.get_device_name(i), 'BF16 OK')
PY
```

如果出现 sm_120 警告，检查是否在 kstate 环境中安装了 cu128 版本，以及节点驱动是否兼容。依赖组合沿用 LLaMA-Factory 0.9.3 和 Transformers 4.51.3。

## 2. 配置教师 API 和本地学生模型

### 2.1 教师模型

在服务器的 Model/config.local.json 中填写以下字段，已有配置时保留其他字段。base_url 填到 API 根路径，程序会追加 /chat/completions。密钥只留在服务器。第 3–5 步和第 10 步会产生 API 调用费用。

```json
{
  "base_url": "https://your-api.example/v1",
  "api_key": "替换为服务器上的密钥",
  "api_workers": 8
}
```

### 2.2 下载或补齐 Qwen3-4B

已有完整模型时跳过下载，把 MODEL_DIR 设置为已有目录。首次下载执行下面两行。

```bash
MODEL_DIR="$HOME/Models/Qwen3-4B"
huggingface-cli download Qwen/Qwen3-4B --local-dir "$MODEL_DIR"
```

如果已有原版模型的三个权重分片、config.json 和 merges.txt，只缺以下四个文件，可以改为执行这条命令。

```bash
huggingface-cli download Qwen/Qwen3-4B model.safetensors.index.json \
  tokenizer.json tokenizer_config.json vocab.json --local-dir "$MODEL_DIR"
```

编辑 Model/config.json 的 sft 字段，保留其他配置。模型路径填包含 config.json 的实际目录。以下采用用户 zzf 的示例路径。

```json
{
  "sft": {
    "model_name_or_path": "/share/home/zzf/Models/Qwen3-4B",
    "cutoff_len": 8192,
    "lora_rank": 16,
    "lora_alpha": 32,
    "learning_rate": 0.0001,
    "num_train_epochs": 2
  }
}
```

验证本地分词器。若出现 vocab_file 为 None，核对路径层级、tokenizer.json 和 vocab.json。

```bash
python - <<'PY'
import json
from pathlib import Path
from transformers import AutoTokenizer
model = Path(json.load(open('Model/config.json'))['sft']['model_name_or_path']).expanduser()
print(model, len(AutoTokenizer.from_pretrained(model, local_files_only=True)))
PY
```

## 3. 从 OR-ShARC 原始数据生成任务

确认 Datasets/OR-ShARC/data/raw/ 下有 id2snippet.json 和 open_retrieval_sharc_train.json、open_retrieval_sharc_dev.json、open_retrieval_sharc_test.json，data/ 下有 negative_scenario_ids.txt。已有同一版本的任务文件时直接复用，避免重复生成。

```bash
python Datasets/OR-ShARC/data/data_preprocessing.py \
  --model "$API_MODEL" --limit 2000 50 50 --seed 42 \
  --batch-size 8 --workers 8 --output-dir "$EP"
ls -lh "$EP"/{train,dev,test}.json
```

目标是生成 200 个训练任务、50 个开发任务和 50 个测试任务。只有 train.json 用于采集教师轨迹。保留原始 dev/test 供端到端评测。

## 4. 固定三份任务的首轮 Top-5 检索

对每份数据执行一次。若现有文件与任务和检索配置一致，跳过对应 split。变更任务或模型后使用新目录，避免混用版本。

```bash
mkdir -p "$INIT"
for split in train dev test; do
  if [ -f "$INIT/${split}_top5.json" ]; then continue; fi
  python -m KWorld.query_initialization \
    --episodes "$EP/$split.json" --model "$API_MODEL" \
    --top-k 5 --workers 8 --output "$INIT/${split}_top5.json" || break
done
```

## 5. 采集训练集教师轨迹

先跑 4 个任务，再扩到 200 个。保持目录和配置一致，第二次会跳过已保存任务。若已有完整的 200 条轨迹，可以直接进入第 6 步。

```bash
collect_teacher() {
  python -m KWorld.run --agent kstate \
    --episodes "$EP/train.json" --initialization "$INIT/train_top5.json" \
    --model "$API_MODEL" --ksc-model "$API_MODEL" --user-model "$API_MODEL" \
    --limit "$1" --max-turns 10 --workers 8 --output-dir "$TEACHER" "${@:2}"
}
collect_teacher 4
```

确认接口和输出正常后继续。

```bash
collect_teacher 200
python - "$TEACHER" <<'PY'
import json, sys
from collections import Counter
from pathlib import Path
root = Path(sys.argv[1])
pred = json.loads((root/'predictions.json').read_text())
pred.pop('summary', None)
trace = json.loads((root/'diagnostics.json').read_text())
print('任务数', len(pred), '轨迹数', len(trace), Counter(r['status'] for r in pred.values()))
PY
```

API 异常修复后可执行 `collect_teacher 200 --retry-errors`。保留整个教师目录用于恢复。导出程序读取 manifest.json 和 diagnostics.json，不按任务最终成败筛选。

## 6. 一次导出三个角色的训练、验证和测试数据

```bash
TEACHER=artifacts/train_kstate_teacher_v1
DATA=artifacts/sft/teacher_v1
python -m KState.SFT.export --teacher-run "$TEACHER" \
  --output-dir "$DATA" --dev-fraction 0.1 --test-fraction 0.1 --seed 4
```

使用空目录。再次导出可先执行 `DATA=artifacts/sft/teacher_v2`。程序先按 episode 划分，再去重。200 个训练任务对应 160/20/20 个 episode，每个 episode 可产生多次调用。三个角色共享同一划分。跨集合重复输入优先保留 test，再保留 dev，最后保留 train。

输出只有 dataset_info.json 和下列九份 JSON。每条只含 system、user、assistant 组成的 messages。终端显示各集合保留、过滤和重复数量。程序使用当前提示词，自动跳过失败、截断、解析不一致和不符合结构的调用。语义错误仍可能保留。

| 角色 | 训练 | 验证 | 独立测试 |
| --- | --- | --- | --- |
| KSC，build/map 共用 | ksc_train.json | ksc_dev.json | ksc_test.json |
| 前置策略 | pre_policy_train.json | pre_policy_dev.json | pre_policy_test.json |
| 后置策略 | post_policy_train.json | post_policy_dev.json | post_policy_test.json |

这里的 test 来自训练任务内部划分。训练入口只读取 train/dev。第 10 步使用 OR-ShARC 原始任务划分，评测完整对话。

## 7. 检查配置、分词和八卡启动

```bash
python -m KState.SFT.train --data-dir "$DATA" --output-dir "$OUT/ksc_v1" \
  --role ksc --devices "$GPUS" --dry-run
python -m KState.SFT.train --data-dir "$DATA" --output-dir "$OUT/ksc_v1" \
  --role ksc --devices "$GPUS" --check
python -m KState.SFT.train --data-dir "$DATA" --output-dir "$OUT/ksc_smoke_8gpu" \
  --role ksc --devices "$GPUS" --smoke
```

第一条只打印配置。第二条检查分词和 loss mask，只有 assistant 输出参与 loss，超过 cutoff_len 的样本整条跳过。第三条每卡 1 条，跑两个优化步并保存，确认 smoke 目录已生成 adapter_config.json 和 adapter_model.safetensors。正式训练会再次自动检查分词。

## 8. 正式训练

```bash
python -m KState.SFT.train --data-dir "$DATA" --output-dir "$OUT/ksc_v3" \
  --role ksc --devices "$GPUS" --batch-size 4 --eval-batch-size 4 --grad-accum 1
```

单机 DDP 每卡一个进程。默认 BF16、TF32、SDPA、按长度分组、融合 AdamW 和梯度检查点。八卡全局 batch 为 32。梯度累积由 --grad-accum 控制。省略 --devices 时优先继承 CUDA_VISIBLE_DEVICES 数字列表。

- 要维持旧全局 batch 16，或显存不足，改用 --batch-size 2 --eval-batch-size 2 并更换输出目录。
- 有显存余量时可加 --no-gradient-checkpointing 对照测速。另开终端运行 `watch -n 1 nvidia-smi`。比较相同数据完整训练的 train_results.json 中 effective_tokens_per_sec，它是单卡估计值。
- 中断后原命令可恢复最近完整 checkpoint。保留相邻 .sft 目录，里面有训练配置、恢复签名和必要的长度过滤数据。已完成任务自动跳过。变更数据、批量或设备时换新目录。

只评测 KSC 时直接到第 9 步。如果还要训练另外两个独立 LoRA，依次执行以下可选命令。

```bash
for role in pre_policy post_policy; do
  python -m KState.SFT.train --data-dir "$DATA" --output-dir "$OUT/${role}_v3" \
    --role "$role" --devices "$GPUS" || break
done
```

## 9. 合并 LoRA 与基础模型

默认使用最终 adapter。要选某个 checkpoint，把 ADAPTER 改为其完整路径，并为 MERGED 指定新目录。CPU 合并需要足够主机内存和磁盘空间。

```bash
BASE=$(python -c "import json, pathlib; print(pathlib.Path(json.load(open('Model/config.json'))['sft']['model_name_or_path']).expanduser().resolve())")

OUT=artifacts/sft/checkpoints
MERGED=artifacts/sft/merged

mkdir -p "$MERGED"

for role in pre_policy post_policy; do

  echo "========================================"
  echo "Merging ${role} ..."
  echo "========================================"

  llamafactory-cli export \
    --model_name_or_path "$BASE" \
    --adapter_name_or_path "$OUT/${role}_v3" \
    --template qwen3 \
    --finetuning_type lora \
    --export_dir "$MERGED/${role}_v3" \
    --export_size 2 \
    --export_device cpu || break

  echo "${role} merged successfully."
  ls -lh "$MERGED/${role}_v3"
done
```

确认有 config.json、分词器和合并权重。后续评测传入整个合并模型目录。

## 10. 先跑开发集，再跑独立测试集

KState.SFT.evaluate 只替换 KSC。前后置策略和用户模拟器仍调用 API。示例使用单卡推理，轮数预算与教师采集一致。不同候选模型使用不同输出目录。

```bash
evaluate_full() {
  python -m KState.SFT.evaluate \
    --devices 0,1,2,3,4,5,6,7 \
    --merged-model "$MERGED_KSC" \
    --pre-merged "$MERGED_PRE" \
    --post-merged "$MERGED_POST" \
    --user-model "$API_MODEL" \
    --episodes "$EP/$1.json" \
    --initialization "$INIT/${1}_top5.json" \
    --limit "${2:-50}" \
    --max-turns 5 \
    --workers 1 \
    --output-dir "artifacts/${1}_kstate_full_sft_8gpu_v3_nevigate_weight_0.00"
}
evaluate_full dev
```

用开发集比较联合成功率、案例选择准确率、平均轮数和错误数。确定模型后再执行测试并生成汇总表。

```bash
evaluate_full test
python KWorld/Evaluation/analyze.py --runs artifacts/test_ksc_sft_v1 \
  --output-dir KWorld/Evaluation/results/ksc_sft_v1 --no-plots
```

最终汇总见 KWorld/Evaluation/results/ksc_sft_v1/main_results.csv。逐任务结果和调用轨迹在 artifacts/test_ksc_sft_v1/predictions.json 和 diagnostics.json。