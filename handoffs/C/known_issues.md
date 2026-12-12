# 已知问题与待办事项（Agent C）

1. **给 D 的 `runner.py` 两个 Bug 反馈（已由 D 修复，保留历史记录）**：
   - `src/melody_diffusion/experiments/runner.py` 第 597 行 `light_t` 未定义、第 496/506 行交叉测试误用 `processes[input_mech]` 与加噪步数的问题，**已由 D 在 `origin/d-experiments` 提交 `9470c6b` 中采纳修复**。
2. **退火反向采样参数的验证集来源与双解码口径确认**：
   - `sample_reverse` 的 `temp_min=0.25`、`temp_max=0.80`、`argmax_final_step=True` 是在最终贝叶斯因式分解双流架构定型后，**严格在 41 片段验证集上对比 `[0.20, 0.80]` 与 `[0.25, 0.80]` 选定的**（未在测试集上调参）；在更早的上一代中间模型（未含 `InputLikelihoodBias` 前的 `relhead`）曾用 `temp=[0.35, 0.80]` 跑过一次 8 片段 `--profile smoke` 联调并以此定位出 `p_x0 / Qbar_t` 失配问题，定型后全部分数与超参数仅在验证集选定。
   - **已书面确认 D 的双口径方案**：主表采用默认解码，同时并列纯采样（温度 1.0、`argmax_final_step=False`），并在结论边界中写明“轻噪声 `t=4/10` 下优于原样保留依赖退火 + 末步 MAP 解码”；不再额外增设第三套解码配置。
3. **已完成 3 个训练种子（`seed 17, 18, 19`）并正式授权 D 本地复跑**：
   - 因仓库约定不提交 `.pt` 权重文件，C 已跑完 `seed 17, 18, 19` 共 6 次正式训练并在 `FOR_D.md` 公布逐项指标与 SHA-256；同时书面授权 D 直接使用同一 `configs/train.yaml` 在本地复跑 `seed 18` 与 `seed 19` 纳入多随机种子统计。
4. **跨平台 `.pt` 文件 SHA-256 不逐字节对齐说明**：
   - 同配置、同随机种子下，D（macOS / Python 3.13.12 / torch 2.15.0）与 C（Windows / Python 3.14.7 / torch 2.15.0+cpu）训练过程与指标（`best_epoch`、`global_steps`、`best_val_loss`、`t0_copy_acc`）逐项完全一致，但 `.pt` 二进制文件 SHA-256 随平台与序列化环境变化（如 `seed=17` 在 C 为 `13a3a9c6` / `4baf1952`，在 D 为 `309375eb` / `196d2fcd`）。报告中按“同配置重训结果一致、权重文件哈希随环境变化”表述。
5. **上游冻结状态说明**：截至本次更新，A 的 `split_v1.json` 仍标为 `draft_not_frozen`（等待 E 签署 10 段人工试听核查）；若后续 G1/G2 冻结导致数据或过程配置变更，须同步重训。
6. **分支与运行耗时提醒**：C 的代码继续保持在 `agent-c-model` 分支（不覆盖 D 在 `origin/agent-c` / `d-experiments` 的工作）。
7. **PyYAML 版本说明**：`pyproject.toml` 使用 `PyYAML>=6.0.2`（Python 3.14 Windows 下安装 `6.0.4`），`music21==9.9.1` 与 `pytest==8.4.2` 保持严格锁定。
