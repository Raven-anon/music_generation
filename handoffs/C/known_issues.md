# 已知问题与待办事项（Agent C）

1. **正式训练等待 G1/G2 冻结**：当前仓库中 A 的数据仍为 `draft_not_frozen`（待 E 人工对谱试听），B 的 `src/melody_diffusion/processes/` 与 `configs/process_*.yaml` 尚未合入。按协议第 8.2 节要求，尚未执行正式双模型训练；当前 `runs/*_smoke` 均显式标记了 `smoke: true` 与 `process_source: mock_placeholder_not_frozen`，不可用于正式实验或报告结论。
2. **PyTorch CUDA 轮子**：本机配备 NVIDIA GeForce GTX 1660 Ti（6 GiB），但默认 PyPI 安装的是 `torch==2.15.0+cpu`。正式训练如需启用 GPU 加速，可在 `.venv` 中按对应 CUDA 版本重装带 CUDA 的 PyTorch 轮子（如 `--index-url https://download.pytorch.org/whl/cu124`），代码已原生支持 `--device auto|cuda|cpu` 并自动记录 GPU 型号。
3. **PyYAML 版本约束**：A 的 `handoffs/A/requirements-a.txt` 固定为 `PyYAML==6.0.2`，该版本在 Python 3.14 Windows 下无预编译轮子且源码编译依赖 MSVC；因此在 `pyproject.toml` 中放宽为 `PyYAML>=6.0.2`（本机安装 `6.0.4`），同时严格保留 `music21==9.9.1` 与 `pytest==8.4.2`。已验证与 A 的数据产出 SHA-256 完全一致。
4. **验证损失不可跨机制直接对比**：`uniform` 与 `local` 在同一时间步下的恢复难度不同，`metrics.csv` 中的 `val_loss` 仅用于各自早停与 checkpoint 选择，不可直接比较两者数值大小。
