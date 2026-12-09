# C 模型、训练与采样模块：交接说明

状态：
- 代码、配置、打包环境与单元测试：`ready_for_review`
- 正式双模型权重（G3）：`blocked`（等待 G1 数据冻结与 G2 Agent B 随机过程模块冻结后再运行正式训练，当前仅完成 `--smoke` 端到端诊断与单元测试，未用 mock 过程或未冻结草案冒充正式模型）

## 交付内容

- 工程与依赖：`pyproject.toml`、`.gitignore`、`src/melody_diffusion/__init__.py`、`handoffs/C/requirements-c.txt`
- 配置文件：`configs/model.yaml`、`configs/train.yaml`
- 模型与训练：`src/melody_diffusion/models/denoiser.py`、`src/melody_diffusion/models/process_adapter.py`、`src/melody_diffusion/train.py`
- 反向采样与条件生成：`src/melody_diffusion/sample.py`
- 单元测试：`tests/test_model.py`、`tests/test_sampling.py`（共 12 项，连同 A 的 18 项合计 30 项全部通过）

## 从安装到加载权重生成样本的完整命令

### 1. 安装环境（项目根目录执行）

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:     source .venv/bin/activate
python -m pip install -e ".[dev]"
```

### 2. 运行全部单元测试（验证 A + C）

```bash
python -m pytest -v tests/test_encoding.py tests/test_data_split.py tests/test_model.py tests/test_sampling.py
```

### 3. 烟雾测试（当前 G1/G2 冻结前可用）

先运行 A 的本地数据准备（或加 `--synthetic-smoke` 用玩具数据）：

```bash
python -m melody_diffusion.data.prepare --config configs/data.yaml
python -m melody_diffusion.train --config configs/train.yaml --process uniform --seed 17 --device cpu --smoke --allow-mock-process
python -m melody_diffusion.train --config configs/train.yaml --process local --seed 17 --device cpu --smoke --allow-mock-process
```

### 4. 正式训练（G1 + G2 冻结后，直接运行，无需 `--allow-mock-process`）

```bash
python -m melody_diffusion.train --config configs/train.yaml --process uniform --seed 17
python -m melody_diffusion.train --config configs/train.yaml --process local --seed 17
```

每次运行将在 `runs/<run_id>/` 下生成：
- `best.pt` / `last.pt`
- `config_resolved.yaml`
- `metrics.csv`
- `metadata.json`（含数据/词表/过程/配置/权重 SHA-256、种子、设备、步数、停止原因）

### 5. 加载权重执行重建或给定节奏生成

```bash
python -m melody_diffusion.sample \
  --checkpoint runs/uniform_seed17/best.pt \
  --manifest results/inputs/reconstruction.jsonl \
  --out results/predictions/uniform_seed17.jsonl
```

## 给各角色的对接说明

- **给 A**：已在 `pyproject.toml` 中纳入 `music21==9.9.1`、`PyYAML>=6.0.2`、`pytest==8.4.2`，并实测通过 `prepare`、`audit` 与 `load_split`（Python 3.14.7 Windows 下生成的 `dataset_sha256` 与 `vocabulary_sha256` 与 `handoffs/A/acceptance.json` 完全一致）。
- **给 B**：`src/melody_diffusion/models/process_adapter.py` 会自动导入 `melody_diffusion.processes.build_process(config, K)` 并读取 `configs/process_uniform.yaml` / `configs/process_local.yaml`。支持 PyTorch Tensor 或 NumPy ndarray 后端；请确保暴露 `Q`、`Qbar`、`corrupt(pitch_ids, t, generator)`、`reverse_probs(xt, p_x0, t)`（及可选 `terminal_prior`）。
- **给 D**：`sample.py` 输出 JSONL 已完整对齐协议第 6 节字段（`sample_id, run_id, task, clip_id, group_id, source_noise, model_process, source_t, reverse_t, noise_seed, sample_seed, tokens, input_sha256, checkpoint_sha256, status`），支持 `task="reconstruction"` 和 `task="generation"`，单条失败会写 `status="failed:..."` 而非静默丢弃。
- **给 E**：训练方法与硬件/耗时说明素材见 `handoffs/C/report_notes.md`；正式训练完成后将更新 `runs/` 权重哈希与正式损失日志。
