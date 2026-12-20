# OR-ShARC Baseline 评测（500 题，最多 10 轮）

## 0. 设置变量

在跑 GRPO 测试的终端执行。新终端请把 `EP`、`INIT`、`EVAL` 设为上次测试的实际目录。复用已有测试题和首轮检索结果，跳过数据生成。

```bash
cd /share/home/zzf/HUAWEI
conda activate kstate

export EP="${EP:-Datasets/OR-ShARC/data/episode}"
export INIT="${INIT:-artifacts/initialization}"
export EVAL="${EVAL:-artifacts/eval}"
export API_MODEL=gpt-6.1-sol WORKERS=8
export TEST_N=500 TURNS=5 NEGATIVE_WEIGHT=0.25
export BASELINE="$EVAL/baseline_${API_MODEL}_t${TURNS}"
```

确认 `Model/config.local.json` 已配置 `base_url` 和 `api_key`。四组实验均通过 API 运行，无需启动 vLLM。

## 1. 核对测试集并运行

沿用 GRPO 评测时的代码。确认 KState（PE）和 ContentOnly 已关闭末轮 `budget_top1` 保底，`--max-turns` 只控制轮数。GPS 固定使用共享首检的第 1 条，ProductAgent 保留原方法的末轮 Top-1 作答。

默认依次运行四组，每组 500 题。只测一组时，把最后一行替换为对应命令，例如 `run_baselines gps`。

```bash
run_baselines() {
  python - "$EP/test.json" "$INIT/test_top5.json" "$EVAL/grpo_test/manifest.json" <<'PY' || return 1
import json, os, sys
from pathlib import Path
from KWorld.query_initialization import digest, validate_entries
from KWorld.user_simulator import USER_REPLY_PROTOCOL

test, init, manifest = map(Path, sys.argv[1:])
corpus = Path("Datasets/OR-ShARC/data/raw/id2snippet.json")
m = json.loads(manifest.read_bytes())
expected = dict(limit=int(os.environ["TEST_N"]), max_turns=int(os.environ["TURNS"]),
                user_model=os.environ["API_MODEL"], user_reply_protocol=USER_REPLY_PROTOCOL,
                negative_weight=float(os.environ["NEGATIVE_WEIGHT"]),
                episodes_sha256=digest(test), initialization_sha256=digest(init),
                corpus_sha256=digest(corpus))
tasks, frozen = json.loads(test.read_bytes()), json.loads(init.read_bytes())
if len(tasks) != 500 or frozen["top_k"] != 5:
    sys.exit("请使用已有的 500 题 test.json 和 test_top5.json")
validate_entries(frozen, tasks, json.loads(corpus.read_bytes()))
print("已核对 GRPO 测试集、首轮检索、语料和评测配置")
PY

  local agent
  for agent in "$@"; do
    python -m KWorld.run --agent "$agent" \
      --episodes "$EP/test.json" --initialization "$INIT/test_top5.json" \
      --model "$API_MODEL" --ksc-model "$API_MODEL" --user-model "$API_MODEL" \
      --limit "$TEST_N" --max-turns "$TURNS" --workers "$WORKERS" \
      --negative-weight "$NEGATIVE_WEIGHT" \
      --output-dir "$BASELINE/$agent" || return 1
  done
}

run_baselines gps productagent contentonly kstate
```

中断后重跑原命令即可续跑，保留各目录的 `manifest.json`、`predictions.json` 和 `diagnostics.json`。已记录的 `error` 默认计入分母。

## 2. 汇总主表

四组完成后执行。主表保存到 `$BASELINE/main_results.csv`，原始评测记录不变。

```bash
python - "$BASELINE" <<'PY'
import subprocess, sys, tempfile
from pathlib import Path

root = Path(sys.argv[1])
runs = [root / name for name in ("gps", "productagent", "contentonly", "kstate")]
table = root / "main_results.csv"
with tempfile.TemporaryDirectory(dir=root) as tmp:
    subprocess.run([sys.executable, "KWorld/Evaluation/analyze.py", "--runs", *runs,
                    "--output-dir", tmp, "--no-plots"], check=True, stdout=subprocess.DEVNULL)
    (Path(tmp) / table.name).replace(table)
print(table.read_text(), end="")
PY
```

确认四行的 `n` 均为 `500`。查看 `joint_success`、`case_selection_accuracy`、`mean_clarification_replies` 和 `errors`。
