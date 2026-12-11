# 已知问题与待办事项（Agent C）

1. **上游冻结状态说明**：本次 `uniform_seed17` 与 `local_seed17` 使用了 A 的 299 段真实数据（`dataset_sha256=cb456abd...`）与 B 的 `T=350` 正式过程配置（`configs/process_uniform.yaml`、`configs/process_local.yaml`）。截至训练完成时，A 的 `split_v1.json` 仍标为 `draft_not_frozen`（等待 E 签署 10 段人工试听核查）；若后续 G1/G2 冻结导致数据哈希或 `T`/`beta` 发生变更，请用新 `run_id` 重跑这两条训练命令。
2. **分支命名提醒**：远端仓库中 `origin/agent-c` 分支已被 D 成员占用（提交内容为第 4 部分前置工作），因此 C 的全部提交保持在 `agent-c-model` 分支，合并入主分支时请勿覆盖对方工作。
3. **验证损失不可跨机制直接对比**：`uniform_seed17`（最优验证损失 2.601）与 `local_seed17`（最优验证损失 2.455）在相同时间步 $t$ 下面对的输入损坏程度不同，验证损失数值仅用于各自早停选点，不能直接作为模型优劣结论。
4. **单训练种子与设备说明**：当前已完成主种子 `seed=17` 的两套完整模型（CPU 训练耗时约 102s / 146s）。若 D 后续需要评估训练随机性，可按相同命令补充 `seed=29`、`seed=43`；如需使用本机 GTX 1660 Ti 加速，可在 `.venv` 安装 CUDA 版 PyTorch 后传入 `--device cuda`。
5. **PyYAML 版本说明**：`pyproject.toml` 使用 `PyYAML>=6.0.2`（本机 Python 3.14 安装 `6.0.4`）以避免 Windows 下无 cp314 轮子触发 MSVC 编译失败；`music21==9.9.1` 与 `pytest==8.4.2` 保持严格锁定。
