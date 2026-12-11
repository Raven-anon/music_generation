# 给 D 同学的核验与联调说明（C 模块 v2 升级完成）

C 分支（`agent-c-model`）已完成针对此前 D 反馈的架构、训练与采样全面升级，并通过全量单元测试（55/55）以及基于 D 最新评估脚本的 **51 片段 / 18 作品全量基准核验**。本文件汇总了：**升级前后指标对比、模型拉取与本地重训核验命令、我们在核验时发现的 D 侧 `runner.py` 两处 Bug 修复建议，以及 CPU 批处理运行说明**。

> 注：本文件仅存放在 `handoffs/C/`，不修改 D 的任何代码文件；请 D 在合入后按需修改自己的 `experiments/runner.py`。

---

## 一、v2 核心改进与全量 51 片段基准结果

在不引入任何音乐先验规则、保持 `uniform` 与 `local` **100% 同一网络结构（523,403 参数）、同一时间步采样分布（`inverse_linear`: $p(t)\propto 1/(t+3)$）、同一损失函数与训练预算（EMA `decay=0.99` + `val_loss` 与训练权重对齐）**的前提下，重点修复了旧版退化为边缘分布的问题：

### 1. 关键验收门（Acceptance Gates）全部通过

| 验收项 | 门槛要求 | `uniform` (v2) | `local` (v2) | 状态 |
| :--- | :---: | :---: | :---: | :---: |
| `t0_copy_accuracy` | $\ge 0.99$ | **`1.0`** | **`1.0`** | PASS |
| `input_sensitivity (t=4)` | $> 0.05$ | **`0.414634`** | **`0.195122`** | PASS |
| `recovers_better_at_light_than_heavy` | 轻噪声 > 重噪声 | matched & cross 全通过 | matched & cross 全通过 | PASS |

### 2. Matched 重建全 6 档噪声水平全面超越 `keep` 与 `smooth` 基线

在 51 片段全量基准（`verify_d_full_batched.py`，直接调用 `origin/d-experiments` 的 `score_prediction` / `summarise` / `acceptance_gates`）下，两个模型的匹配条件（`uniform|uniform`、`local|local`）在全部 6 个噪声档位均严格优于 `baseline_keep` 与 `baseline_smooth`：

| 条件 | `t=4` | `t=10` | `t=25` | `t=50` | `t=100` | `t=350` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`uniform\|uniform` (v2)** | **0.8428** | **0.6374** | **0.2861** | **0.1018** | **0.0719** | **0.0791** |
| `uniform` 基线 (`keep` / `smooth`) | 0.8273 / — | 0.6108 / — | 0.2679 / — | 0.0709 / — | 0.0271 / 0.0503 | 0.0269 / 0.0498 |
| **`local\|local` (v2)** | **0.8544** | **0.6684** | **0.3593** | **0.1071** | **0.0785** | **0.0785** |
| `local` 基线 (`keep` / `smooth`) | 0.8281 / — | 0.6334 / — | 0.3127 / — | 0.0664 / 0.0727 | 0.0279 / 0.0478 | 0.0279 / 0.0478 |

- 当前 D 侧 `runner.py` 逻辑下的 cross 单元（`t=4`）：`uniform|local = 0.8244`（vs `0.8281`）、`local|uniform = 0.8207`（vs `0.8273`）。

### 3. 30 片段无条件采样统计（退火反向采样）

采用 `sample_reverse`（`temp_min=0.25`, `temp_max=0.80`, `argmax_final_step=True`）采样 30 片段：

| 组别 | `mean_abs_int` | `turns` | `pitch_range` | `distinct_pitches` |
| :--- | :---: | :---: | :---: | :---: |
| `real` | 2.173 | 4.27 | 10.63 | 6.77 |
| `uniform` (v2) | 2.713 | 6.17 | 9.50 | 6.20 |
| `local` (v2) | 3.153 | 6.50 | 10.77 | 6.13 |

---

## 二、如何拉取 C 的更新并复现/核验权重

### 1. 合入分支并运行 C 侧单元测试

```powershell
git fetch origin
git merge origin/agent-c-model
.\.venv\Scripts\python.exe -m pytest -v
```

预期：`55 passed`（我们本次实测为 `55 passed in 28.15s`）。

### 2. 重训（因为仓库按约定不提交 `.pt` 二进制文件）

```powershell
.\.venv\Scripts\python.exe -m melody_diffusion.train --config configs/train.yaml --process uniform --seed 17 --out runs/uniform_seed17
.\.venv\Scripts\python.exe -m melody_diffusion.train --config configs/train.yaml --process local --seed 17 --out runs/local_seed17
```

本地正式训练结果与校验码参考（也可直接对照 `runs/*/metadata.json`）：

- **`runs/uniform_seed17/best.pt`**
  - `best_epoch=42/102`, `global_steps=714`, `best_val_loss=0.628973`, `train_t0_copy_acc=1.0`, `val_t0_copy_acc=1.0`, `total_time_sec=299.563`
  - SHA-256: `13a3a9c602919b263899ab1cf85c63a481174a7b0e29131c355aa11c1abf24c0`
- **`runs/local_seed17/best.pt`**
  - `best_epoch=39/99`, `global_steps=693`, `best_val_loss=0.485501`, `train_t0_copy_acc=1.0`, `val_t0_copy_acc=1.0`, `total_time_sec=292.214`
  - SHA-256: `4baf1952e3a7f5659dbfd2ae19832e93e974b4bffd8a9520363c391827990e93`

Windows PowerShell 校验命令：

```powershell
Get-FileHash runs/uniform_seed17/best.pt -Algorithm SHA256
Get-FileHash runs/local_seed17/best.pt -Algorithm SHA256
```

---

## 三、我们在联调 `origin/d-experiments` 时发现的 `runner.py` 两处 Bug

我们在本地临时检出 `origin/d-experiments:src/melody_diffusion/experiments/runner.py` 跑全量基准时，发现了以下两处代码问题（详见 `handoffs/C/known_issues.md`，这里给出定位行号与最小改动示例）：

### Bug 1：第 597 行引用了未定义变量 `light_t`（直接导致 `NameError`）

位置：`src/melody_diffusion/experiments/runner.py` 第 596-597 行：

```python
# 当前代码（会抛 NameError: name 'light_t' is not defined）：
gates = acceptance_gates(models, processes, train_clips, summaries, pitch_min,
                         test_clips=test_clips, light_level=light_t, device=device)
```

建议修复为传入非零最轻噪声档 `levels[1]`（与 `recompute_gates` 过滤 `> 0` 后取首档对齐）：

```python
# 建议修改：
gates = acceptance_gates(models, processes, train_clips, summaries, pitch_min,
                         test_clips=test_clips, light_level=levels[1], device=device)
```

### Bug 2：第 496 & 506 行跨机制（Cross-Mechanism）重建使用了加噪核与加噪步数而非模型自身训练核与标定步数

位置：`src/melody_diffusion/experiments/runner.py` 第 493-508 行：

```python
# 当前代码：
for model_name in models:
    entry = models[model_name]
    for input_mech in processes:
        process = processes[input_mech]
        condition = "matched" if model_name == input_mech else "cross"
        mech_levels = levels if input_mech == "uniform" else local_levels
        for t_ref, t_use in zip(levels, mech_levels):
            ...
            pred = _sample_reconstruction(entry, process, noisy,
                                          t_use, 20_000 + sseed, device)
```

问题分析：
1. 在 `condition == "cross"` 时，第 496 行把 `process` 设成了 `processes[input_mech]`（即**制造 `noisy` 的前向加噪核**），并在第 506 行把它和 `input_mech` 对应的 `t_use` 直接传给 `_sample_reconstruction`。
2. 例如 `local<-uniform` 在 `t_ref=50` 时：`t_use=50`，但 `local` 模型训练时使用的转移核是 `processes["local"]` 且等价噪声强度在 `local_levels` 下对应 `140` 步；反之 `uniform<-local` 在 `t_ref=50` 时 `t_use=140`，却把 `uniform` 模型套在了 `local` 的转移矩阵上并从 140 步而非 50 步开始反向去噪。
3. 按照协议定义（以及 `runner.py` 第 557 行 `generation` 已经正确使用的 `processes[entry["process_name"]]`），反向采样应当使用**模型自身训练对应的 `process` 与标定步数 `reverse_t`**：
   - 前向加噪 `noisy` 用 `input_process = processes[input_mech]` 和 `forward_t`（`levels` vs `local_levels`）；
   - 反向去噪重建 `pred` 用 `model_process = processes[entry["process_name"]]` 和 `reverse_t`（当模型是 `uniform` 时取 `t_ref`，当模型是 `local` 时取对应的 `local_levels[idx]`）。

建议修改示例（参考）：

```python
for model_name in models:
    entry = models[model_name]
    model_process = processes[entry["process_name"]]
    reverse_levels = levels if entry["process_name"] == "uniform" else local_levels
    for input_mech in processes:
        input_process = processes[input_mech]
        condition = "matched" if model_name == input_mech else "cross"
        forward_levels = levels if input_mech == "uniform" else local_levels
        for t_ref, forward_t, reverse_t in zip(levels, forward_levels, reverse_levels):
            ...
            # 1) 加噪仍然用 input_process 和 forward_t
            # 2) 重建改为模型自身核与标定步数：
            pred = _sample_reconstruction(entry, model_process, noisy,
                                          reverse_t, 20_000 + sseed, device)
```

---

## 四、CPU 串行 `B=1` 耗时与批处理建议

- v2 `Denoiser` 为保证 `t=0` 复制与上下文指针融合精度，包含 2-stream masked-diagonal 注意力与上下文指针头；在纯 CPU 上按 `B=1` 单条样本调用 `sample_reverse` 时，单步前向约 **7.0–7.6 ms/step**。
- `runner.py` `--profile full` 包含大量 `(model, input_mech, level_t, clip, seed)` 组合（约 50 万次前向步），纯 CPU 串行 `B=1` 预计耗时约 **60 分钟**。
- `sample_reverse` 原生支持 batch 并行：将同一 `(model, input_mech, level_t, sample_seed)` 下的 51 条测试片段（或 3 个 seed 合并为 `batch=153`）打包一次调用，我们在 CPU 上跑完全部 4 个 cell + 30 条生成共耗时 **36 分钟**；若有 CUDA GPU 则会更快。
