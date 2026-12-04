## 数据集处理

对于OR-Sharc，先运行下面的代码，把原始的中间轮次的对话，变成一个初始问题和用户完整背景的episode

```bash
python Datasets/OR-ShARC/data/data_preprocessing.py --model gpt-5-mini --limit 500 100 100 --batch-size 4 --workers 5
```


## 配置模型

编辑 `Model/config.local.json`，填写 API 配置或本地模型路径；已有配置时直接使用。

## 固定首轮检索

每份数据执行一次。后续所有方法和模型复用同一个输出文件。

```bash
python -m KWorld.query_initialization \
  --episodes Datasets/OR-ShARC/data/episode/test.json \
  --model gpt-5-mini --top-k 5 \
  --output artifacts/initialization/test_top5.json
```

## 运行四种方法

先用 `--limit 2` 检查，再改成 `--limit 100`。将 `gpt-5-mini` 替换成要测试的模型名；本地模型名先在 `Model/config.local.json` 的 `local_models` 中注册。

```bash
for agent in kstate contentonly productagent gps; do
  python -m KWorld.run \
    --agent "$agent" \
    --episodes Datasets/OR-ShARC/data/episode/test.json \
    --initialization artifacts/initialization/test_top5.json \
    --model gpt-6.1-sol --ksc-model gpt-6.1-sol --user-model gpt-6.1-sol \
    --limit 8 --max-turns 10 --workers 8 \
    --output-dir "artifacts/test_gpt-6.1-sol_${agent}_smoke"
done
```

切换测试模型时修改 `--model`、`--ksc-model` 和输出目录，保持 `--initialization`、`--user-model`、`--max-turns` 不变。正式运行使用新的输出目录。

## 断点续跑

保留原命令和输出目录，追加 `--resume`。需要重试失败样本时追加 `--resume --retry-errors`。

## 查看结果

```bash
python -c 'import json; from pathlib import Path; [print(p.parent.name, json.loads(p.read_text())["summary"]) for p in sorted(Path("artifacts").glob("test_*/predictions.json"))]'
```

逐轮查看对应目录的 `predictions.json`；排查错误查看 `diagnostics.json`；核对配置和输入查看 `manifest.json`。

## API 并发

在 `Model/config.local.json` 中设置 `"api_workers": 5`，控制 `LLM.batch(...)` 的默认并发请求数。

首轮初始化可追加 `--workers 5`。数据预处理使用 `--batch-size 20 --workers 5`。动态实验使用 `--workers 5` 并行运行独立 episode；同一 episode 内按轮次顺序执行。

## 查看样本进度

运行时显示固定样本总数，例如 `0/10` 到 `10/10`。动态实验完成一个对话更新一次；断点续跑从已有结果数开始。数据预处理指定数量时显示已接受样本数；API 请求和重试不单独计数。


## 结果评估

```bash
python -m pip install matplotlib
python KWorld/Evaluation/analyze.py \
  --runs artifacts/test_gpt-6.1-sol_kstate_smoke \
         artifacts/test_gpt-6.1-sol_contentonly_smoke \
         artifacts/test_gpt-6.1-sol_productagent_smoke \
         artifacts/test_gpt-6.1-sol_gps_smoke \
  --output-dir KWorld/Evaluation/results/gpt-6.1-sol
```

只导出表格时追加 `--no-plots`。其他模型分别执行，替换四个输入目录和输出目录。

## 查看输出

- `main_results.csv`：主结果表。Token 和调用数仅统计助手侧，不含模拟器和共享初始化；不估算货币费用。
- `01_success_by_observed_replies.*`：已有轨迹中，收到指定数量澄清回复之前的累计联合成功率，不代表重新运行不同预算的实验。
- `02_retrieval_coverage_recovery.*`：当前覆盖、累计覆盖、初始 miss 恢复。GPS 使用 Top-1，其他方法使用 Top-5。
- `03_candidate_contraction_retention.*`：KState、ContentOnly 的候选规模与 golden 保留。保留率分母是当轮检索命中数。
- `curves.csv`、`episode_turns.csv`：逐轮统计、分母与审计数据。
- `analysis_manifest.json`：来源哈希和统计约定。

终止后沿用最后状态绘制检索和候选曲线；使用 `curves.csv` 的 `observed` 区分实际观察和沿用。恢复率零分母留空。运行前检查四组已经全部完成且协议一致。
