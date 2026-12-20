# KState GRPO_verl 操作步骤

## 1. 在八卡 Linux 服务器安装环境

将 `KState/GRPO_verl` 上传到项目的 `KState` 下，保留已有的 `KState/GRPO`。若用压缩包，先在项目根目录执行 `unzip -n KState_GRPO_verl.zip`。若缺少旧版，先解压 `KState_GRPO.zip`。

```bash
cd /share/home/zzf/HUAWEI
nvidia-smi
conda create -n kstate-verl python=3.11 -y
conda activate kstate-verl
bash KState/GRPO_verl/install.sh
bash KState/GRPO_verl/run.sh test-code
```

## 2. 填三个 SFT 路径，检查数据

```bash
vi KState/GRPO_verl/models.sh
```

填写合并后的完整模型目录，每个目录包含 `config.json`、分词器和模型权重。不要填 adapter 目录。

```bash
SFT_KSC="/你的路径/ksc_v2"
SFT_PRE="/你的路径/pre_policy_v2"
SFT_POST="/你的路径/post_policy_v2"
```

确认 `Model/config.local.json` 已填写用户模拟器的 `base_url` 和 `api_key`。将 `EP`、`INIT`、`SPLIT_SEED` 改为对应 SFT 的任务目录、初始化目录和导出种子。若用 v3 且导出种子为 4，改为 `episode_v3`、`initialization_v3` 和 `4`。

```bash
export GPUS=0,1,2,3,4,5,6,7
export API_MODEL=gpt-6.1-sol TURNS=5 MODE=lora
export EP=Datasets/OR-ShARC/data/episode_v3
export INIT=artifacts/initialization_v3 SPLIT_SEED=42
bash KState/GRPO_verl/run.sh check
```

## 3. 在第二个终端启动两个固定策略

使用同一台服务器、同一组卡。保持此终端运行，等待两个服务启动完成。

```bash
cd /share/home/zzf/HUAWEI
conda activate kstate-verl
export GPUS=0,1,2,3,4,5,6,7
bash KState/GRPO_verl/run.sh serve
```

## 4. 回到第一个终端跑基线、采样和试训练

从这里开始会调用用户模拟器 API。前六张卡用于 KSC 训练，最后两张分别运行 Pre 和 Post。

```bash
curl -fsS http://127.0.0.1:8011/v1/models
curl -fsS http://127.0.0.1:8012/v1/models
bash KState/GRPO_verl/run.sh baseline
bash KState/GRPO_verl/run.sh sample
bash KState/GRPO_verl/run.sh smoke
cat artifacts/grpo_verl/lora/smoke/progress.json
```

确认 `updates` 大于 0。若为 0，查看 `smoke/metrics/` 下的 `group_counts`、`fixed_errors` 和 `truncations`。需要扩大试跑时执行 `OUT=artifacts/grpo_verl/try2 bash KState/GRPO_verl/run.sh smoke --max-steps 5`。

## 5. 正式训练、续训和导出

```bash
bash KState/GRPO_verl/run.sh train
cat artifacts/grpo_verl/lora/train/progress.json
bash KState/GRPO_verl/run.sh export
```

默认每批 4 题，每题 4 条对话，训练 1 轮，每个有效批次更新 2 次。每 10 批和末批保存。中断后保持设置不变，重新启动固定策略并重跑 `train`。训练结束后在第二个终端按 `Ctrl+C` 停止服务。

## 6. 评测 dev 和 test

默认评测最近保存的批次。指定批次时，先查看已保存的目录并设置 `STEP`。在 dev 选定批次后，保持同一 `STEP` 运行 test。

```bash
ls -d artifacts/grpo_verl/lora/train/global_step_*
# export STEP=20
bash KState/GRPO_verl/run.sh dev
bash KState/GRPO_verl/run.sh test
cat artifacts/grpo_verl/lora/*/report/main_results.csv
```

## 可选操作

全参对照先重启第 3 步的服务，再执行以下命令。

```bash
export MODE=full
unset OUT STEP
bash KState/GRPO_verl/run.sh check
bash KState/GRPO_verl/run.sh smoke
cat artifacts/grpo_verl/full/smoke/progress.json
bash KState/GRPO_verl/run.sh train
bash KState/GRPO_verl/run.sh dev
bash KState/GRPO_verl/run.sh test
```

修改数据、奖励或超参数时换一个输出目录。例如去掉进展奖励。

```bash
export MODE=lora OUT=artifacts/grpo_verl/lora_no_progress
unset STEP
bash KState/GRPO_verl/run.sh train --progress-weight 0
bash KState/GRPO_verl/run.sh dev
```
