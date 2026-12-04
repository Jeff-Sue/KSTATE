## 运行

从 ACL2027_v2 根目录执行：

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
