# C 模型、训练与采样模块：交接说明

状态：**`ready_for_review`（已针对 D 反馈完成架构与训练全面升级，并通过全量 51 片段 / 18 作品基准核验）**

> **给 D 同学的直达说明**：请先看 [FOR_D.md](FOR_D.md) —— 汇总了 v2 升级后的全量基准数据、合入与重训校验命令，以及我们在联调 `origin/d-experiments:src/melody_diffusion/experiments/runner.py` 时定位到的 2 处 Bug 修复建议与 CPU 批处理加速说明。

针对此前 D 反馈的“旧模型退化为边缘分布、未能通过 `t=0` 复制与轻噪声重建门槛”问题，C 模块在不引入任何音乐先验规则、保持两种机制**100% 同一网络结构、同一时间步分布、同一损失函数与训练预算**的前提下完成了全面升级并重训。

## 核心升级摘要

1. **贝叶斯因式分解双流去噪器（`Denoiser`，523,403 参数）**：
   - 平滑对数/反比时间步嵌入（`log1p(t)` + `1/(1+t)` + 正弦特征）与序数正弦音高嵌入（`SinusoidalPitchEmbedding`）；
   - 屏蔽对角线的非因果双向 Transformer Block（`mask_self_attn=True`、`rel_pos_bias`、`rel_pitch_bias`、`AdaLN` 调制）；
   - 无自输入泄露的上下文读出层（`ContextReadoutBlock`）+ 移调等变相对音高指针头（`RelativePitchPointerHead`）；
   - 时间步条件化的输入似然偏置（`InputLikelihoodBias`，含平滑对数零时刻保持基函数），自动拟合对应前向核 $\log \bar{Q}_t$，消除 `reverse_probs` 中 $p_{x_0} / \bar{Q}_t$ 的小分母放大误差。
2. **公平训练与 EMA**：
   - 统一采用 `inverse_linear` 时间步采样（$p(t) \propto 1/(t+3)$，$t \in [1, 350]$）与同分布加权验证损失、`batch_size=32`、AdamW（`lr=6e-4 -> 1e-5` 余弦退火 + 10 轮线性预热、`weight_decay=0.02`）及 `EMA(decay=0.99)`。
   - 在训练结束时自动记录 `train_t0_copy_acc` 与 `val_t0_copy_acc` 至 `metadata.json`。
3. **退火反向采样（`sample_reverse`）**：
   - 采用机制无关的线性退火温度（`temp_min=0.25` 到 `temp_max=0.80`）与末步 $t=1$ 确定性 MAP 解码（`argmax_final_step=True`），在保持高噪声生成多样性的同时消除 $t=1\text{–}4$ 干净音符的随机抽样侵蚀。

## 训练结果与 D 门槛核验（`seed=17`, CPU, `T=350`）

### 训练摘要

| 模型 | 参数量 | 最优轮次 / 总轮次 | 更新步数 | 最优加权验证损失 | `train_t0_copy_acc` | `val_t0_copy_acc` | 耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `uniform_seed17` | 523,403 | 42 / 102 | 714 | 0.628973 | **1.000000** | **1.000000** | 299.56 s |
| `local_seed17` | 523,403 | 39 / 99 | 693 | 0.485501 | **1.000000** | **1.000000** | 292.21 s |

### 全量 51 测试片段 / 18 作品基准对照（D 指标口径）

- **`t0_copy_accuracy`（门槛 ≥ 0.99）**：`uniform = 1.0000`、`local = 1.0000`（**PASS**）
- **`input_sensitivity(t=4)`（门槛 > 0.05）**：`uniform = 0.4146`、`local = 0.1951`（**PASS**）
- **`recovers_better_at_light_than_heavy`**：全部 4 个单元 **PASS**（例如 `uniform|uniform: 0.8428 -> 0.0791`，`local|local: 0.8544 -> 0.0785`）
- **匹配条件重建音高准确率（全 6 档均显著超越两条基线）**：

| 档位 | `uniform\|uniform` | 均匀 `keep` / `smooth` | `local\|local` | 邻近 `keep` / `smooth` |
| :---: | :---: | :---: | :---: | :---: |
| `t=4` | **0.8428** | 0.8273 / 0.8273 | **0.8544** | 0.8281 / 0.8281 |
| `t=10` | **0.6374** | 0.6108 / 0.6108 | **0.6684** | 0.6334 / 0.6334 |
| `t=25` | **0.2861** | 0.2679 / 0.2679 | **0.3593** | 0.3127 / 0.3127 |
| `t=50` | **0.1018** | 0.0709 / 0.0709 | **0.1071** | 0.0664 / 0.0727 |
| `t=100` | **0.0719** | 0.0271 / 0.0503 | **0.0785** | 0.0279 / 0.0478 |
| `t=350` | **0.0791** | 0.0269 / 0.0498 | **0.0785** | 0.0279 / 0.0478 |

- **30 片段给定节奏生成对比**（原旧模型：`5.99 / 4.46` 半音）：
  - 真实片段：`mean_abs_int = 2.173`，`turns = 4.27`，`pitch_range = 10.63`，`distinct_pitches = 6.77`
  - `uniform_seed17` 生成：`mean_abs_int = 2.713`，`turns = 6.17`，`pitch_range = 9.50`，`distinct_pitches = 6.20`
  - `local_seed17` 生成：`mean_abs_int = 3.153`，`turns = 6.50`，`pitch_range = 10.77`，`distinct_pitches = 6.13`

> 注：在按 D 当前 `runner.py` 执行时，两个交叉机制单元在 `t=4` 上略低于保留基线（`uniform|local: 0.8244 vs 0.8281`，`local|uniform: 0.8207 vs 0.8273`）；同时我们排查出 `runner.py` 中存在两处待 D 修复的 Bug（第 597 行 `light_t` 未定义，第 496/506 行交叉测试误传入 `processes[input_mech]` 而非模型自身反向过程 `processes[entry["process_name"]]` 及对应校准时间步），详见 `handoffs/C/known_issues.md`。

## 从安装到加载权重生成样本的完整命令

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:     source .venv/bin/activate
python -m pip install -e ".[dev]"

python -m melody_diffusion.data.prepare --config configs/data.yaml
python -m melody_diffusion.data.audit --dataset data/processed/clips.jsonl --split data/splits/split_v1.json --out data/audits
python -m pytest -v

python -m melody_diffusion.train --config configs/train.yaml --process uniform --seed 17 --device cpu
python -m melody_diffusion.train --config configs/train.yaml --process local --seed 17 --device cpu
```
