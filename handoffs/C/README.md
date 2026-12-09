# C 模型、训练与采样模块：交接说明

状态：**`ready_for_review`**（代码、配置、打包环境、A/B/C 全量 52 项测试、真实 B 过程 `T=350` 下的 `uniform_seed17` 与 `local_seed17` 双模型训练及重建/生成采样验证均已完成；数据来源仍标注 A 的 `draft_not_frozen`，若 G1/G2 最终冻结后数据或过程有改动，可直接用下列命令一键重跑）。

## 交付内容

- **工程与依赖**：`pyproject.toml`、`.gitignore`、`src/melody_diffusion/__init__.py`、`handoffs/C/requirements-c.txt`
- **配置文件**：`configs/model.yaml`、`configs/train.yaml`
- **模型、训练与采样代码**：
  - `src/melody_diffusion/models/denoiser.py`
  - `src/melody_diffusion/models/process_adapter.py`
  - `src/melody_diffusion/train.py`
  - `src/melody_diffusion/sample.py`
- **单元测试**：`tests/test_model.py`、`tests/test_sampling.py`（12 项；连同 A 的 18 项与 B 的 22 项含 PyTorch 测试共 52 项全部通过）
- **本地训练产物（大权重不进 Git，通过共享目录交接）**：
  - `runs/uniform_seed17/`：`best.pt`（SHA-256: `e79b01d3a11937292c1a14b536b7be1d204b0d377f67a93ced3da651fc9fe3d0`）、`last.pt`、`config_resolved.yaml`、`metrics.csv`、`metadata.json`
  - `runs/local_seed17/`：`best.pt`（SHA-256: `d8f0d42d66e821d02739e8756a7aa1f6c9dfd989049e956ce02c84feb26266c3`）、`last.pt`、`config_resolved.yaml`、`metrics.csv`、`metadata.json`
- **损失曲线与报告素材**：`handoffs/C/loss_curves.png`、`handoffs/C/report_notes.md`

## 从安装到加载权重生成样本的完整命令

### 1. 安装环境（项目根目录执行）

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:     source .venv/bin/activate
python -m pip install -e ".[dev]"
```

### 2. 准备数据并运行全量测试（A + B + C）

```bash
python -m melody_diffusion.data.prepare --config configs/data.yaml
python -m melody_diffusion.data.audit --dataset data/processed/clips.jsonl --split data/splits/split_v1.json --out data/audits
python -m pytest -v
```

### 3. 训练双模型（复用同一网络与预算，接入 B 的 `T=350` 过程）

```bash
python -m melody_diffusion.train --config configs/train.yaml --process uniform --seed 17 --device cpu
python -m melody_diffusion.train --config configs/train.yaml --process local --seed 17 --device cpu
```

如需小样本诊断可加 `--smoke`；如需断点续训可加 `--resume`。已完成运行的 `run_id` 会自动跳过，防止覆盖旧权重。

### 4. 加载权重执行重建或给定节奏生成

```bash
python -m melody_diffusion.sample \
  --checkpoint runs/uniform_seed17/best.pt \
  --manifest results/inputs/reconstruction.jsonl \
  --out results/predictions/uniform_seed17.jsonl

python -m melody_diffusion.sample \
  --checkpoint runs/local_seed17/best.pt \
  --manifest results/inputs/reconstruction.jsonl \
  --out results/predictions/local_seed17.jsonl
```

## 训练结果摘要（seed=17, CPU, T=350）

| 模型 | 参数量 | 最优轮次 / 总轮次 | 更新步数 | 最优验证损失 | 停止原因 | 耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `uniform_seed17` | 543,141 | 42 / 62 | 434 | 2.600968 | `early_stopping(patience=20)` | 101.97 s |
| `local_seed17` | 543,141 | 70 / 90 | 630 | 2.454814 | `early_stopping(patience=20)` | 146.42 s |

> 注意：`uniform` 与 `local` 在同一时间步下的预测难度不同，验证损失仅用于各自早停与 checkpoint 选择，不可直接比较数值大小。

## 给各角色的对接说明

- **给 A**：已在 `pyproject.toml` 纳入 `music21==9.9.1`、`PyYAML>=6.0.2`、`pytest==8.4.2`，实测 `prepare` / `audit` / `load_split` 产出 `dataset_sha256`、`vocabulary_sha256` 与 `handoffs/A/acceptance.json` 完全一致。
- **给 B**：已并入 `origin/agent-b-processes` 并在 PyTorch 2.15.0 环境下运行 B 的全部 22 项测试（含原先 B 跳过的 PyTorch 接口测试），全部通过；双模型均直接调用 `melody_diffusion.processes.build_process`（`T=350`）。
- **给 D**：`runs/uniform_seed17/best.pt` 与 `runs/local_seed17/best.pt` 已就绪；`sample.py` 输出完整对齐第 6 节结果字段，且已通过 `t=0/10/50` 重建和 `t=350` 完整生成的 `validate_clip` + `decode_clip` 往返校验。另注：远端 `origin/agent-c` 分支目前存放的是 D 的工作，本模块代码保留在 `agent-c-model` 分支避免冲突。
- **给 E**：损失曲线见 `handoffs/C/loss_curves.png`，训练原理与工程事实见 `handoffs/C/report_notes.md`。
