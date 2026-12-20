# Multi-Backbone, SFT/GRPO & Unseen-Rule Summary

- `test.json`: Total=50, Strictly Unseen Gold Rules=45 (90%), Seen Gold Rules=5 (10%)
- `dev.json`: Total=50, Strictly Unseen Gold Rules=38, Seen Gold Rules=12

| run_label | split | reply_protocol | all_joint_success_pct | all_case_id_acc_pct | all_mean_replies | all_recovery_rate_pct | unseen_joint_success_pct | unseen_case_id_acc_pct | unseen_recovery_rate_pct | seen_joint_success_pct | completed | information_exhausted | errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Llama-3.1-8B-Instruct | kstate | test.json | test_gpt-6.1-sol_gps_smoke | 36.0 | 58.0 | 2.68 | 33.33 | 37.78 | 57.78 | 33.33 | 20.0 | 49 | 0 | 1 |
| Llama-3.1-8B-Instruct | contentonly | test.json | test_gpt-6.1-sol_gps_smoke | 42.0 | 56.0 | 3.64 | 50.0 | 44.44 | 57.78 | 50.0 | 20.0 | 48 | 0 | 2 |
| Llama-3.1-8B-Instruct | productagent | test.json | test_gpt-6.1-sol_gps_smoke | 36.0 | 52.0 | 4.0 | 100.0 | 35.56 | 53.33 | 100.0 | 40.0 | 50 | 0 | 0 |
| Llama-3.1-8B-Instruct | gps | test.json | test_gpt-6.1-sol_gps_smoke | 8.0 | 12.0 | 0.7 | 0.0 | 8.89 | 13.33 | 0.0 | 0.0 | 7 | 22 | 21 |
| Qwen3-8B | kstate | test.json | test_gpt-6.1-sol_gps_smoke | 34.0 | 56.0 | 1.9 | 0.0 | 33.33 | 55.56 | 0.0 | 40.0 | 50 | 0 | 0 |
| Qwen3-8B | contentonly | test.json | test_gpt-6.1-sol_gps_smoke | 32.0 | 60.0 | 2.44 | 16.67 | 35.56 | 62.22 | 16.67 | 0.0 | 50 | 0 | 0 |
| Qwen3-8B | productagent | test.json | test_gpt-6.1-sol_gps_smoke | 34.0 | 56.0 | 4.0 | 83.33 | 33.33 | 53.33 | 83.33 | 40.0 | 50 | 0 | 0 |
| Qwen3-8B | gps | test.json | test_gpt-6.1-sol_gps_smoke | 16.0 | 24.0 | 0.92 | 0.0 | 17.78 | 26.67 | 0.0 | 0.0 | 17 | 24 | 9 |
| SFT/test_kstate_full_sft_8gpu_v1 | test.json | test_gpt-6.1-sol_gps_smoke | 44.0 | 60.0 | 2.62 | 50.0 | 44.44 | 60.0 | 50.0 | 40.0 | 49 | 0 | 1 |
| SFT/test_kstate_full_sft_8gpu_v2 | test.json | test_gpt-6.1-sol_gps_smoke | 52.0 | 70.0 | 2.08 | 83.33 | 53.33 | 71.11 | 83.33 | 40.0 | 48 | 0 | 2 |
| GRPO/test_000040 | test.json | test_gpt-6.1-sol_gps_smoke | 52.0 | 66.0 | 2.1 | 66.67 | 55.56 | 66.67 | 66.67 | 20.0 | 44 | 0 | 6 |
| GRPO/baseline | dev.json | test_gpt-6.1-sol_gps_smoke | 36.0 | 46.0 | 2.46 | 18.18 | 39.47 | 47.37 | 28.57 | 25.0 | 43 | 0 | 7 |
