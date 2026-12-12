# C 模型、训练与采样模块：交接说明

状态：**`ready_for_review`（已完成 v2 升级、三种子 `17/18/19` 全部 6 次正式训练、验证集 3×3 稳定性核验，并正式答复 D 的全部四项催办请求）**

> **给 D 同学的直达说明**：请直接看 [FOR_D.md](FOR_D.md) —— **第零节**已逐条正式答复 [handoffs/D/TODO.md](../D/TODO.md) 全部四项请求（温度 `0.25/0.80` 仅在验证集确定、确认主表与纯采样并列、补齐 `seed 18/19` 并授权 D 用同一配置本地重训、确认跨环境 `.pt` SHA-256 差异表述），正文保留 v2 全量基准核验与复现命令。

针对此前 D 反馈的“旧模型退化为边缘分布、未能通过 `t=0` 复制与轻噪声重建门槛”问题，C 模块在不引入任何音乐先验规则、保持两种机制**100% 同一网络结构、同一时间步分布、同一损失函数与训练预算**的前提下完成了全面升级并完成 3 个训练种子（`17, 18, 19`）重训。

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
   - 采用机制无关的线性退火温度（`temp_min=0.25` 到 `temp_max=0.80`）与末步 $t=1$ 确定性 MAP 解码（`argmax_final_step=True`），在保持高噪声生成多样性的同时消除 $t=1\text{–}4$ 干净音符的随机抽样侵蚀（所有温度比较仅在 41 片段验证集完成）。

## 三种子正式训练结果（`seed=17, 18, 19`, CPU, `T=350`）

| 运行 ID | 参数量 | 最优轮 / 总轮 | 更新步数 | 最优加权验证损失 | `train_t0_copy_acc` | `val_t0_copy_acc` | 验证集 3×3 `t=4`（vs `keep 0.8004/0.8108`） | 耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `uniform_seed17` | 523,403 | 42 / 102 | 714 | `0.628973` | **1.000000** | **1.000000** | `0.8273` (`+0.0269`) | 299.56 s |
| `uniform_seed18` | 523,403 | 26 / 86 | 602 | `0.657232` | **1.000000** | **1.000000** | `0.8176` (`+0.0172`) | 219.93 s |
| `uniform_seed19` | 523,403 | 46 / 106 | 742 | `0.647146` | **1.000000** | **1.000000** | `0.8235` (`+0.0231`) | 263.51 s |
| `local_seed17` | 523,403 | 39 / 99 | 693 | `0.485501` | **1.000000** | **1.000000** | `0.8245` (`+0.0137`) | 292.21 s |
| `local_seed18` | 523,403 | 29 / 89 | 623 | `0.523168` | **1.000000** | **1.000000** | `0.8214` (`+0.0106`) | 222.25 s |
| `local_seed19` | 523,403 | 24 / 84 | 588 | `0.517312` | **1.000000** | **1.000000** | `0.8133` (`+0.0025`) | 211.56 s |

- **3 种子均值 ± 样本标准差**：
  - `uniform`：`best_val_loss = 0.644450 ± 0.014321`，单种子验证集 `t=4` 默认解码 `0.849926 ± 0.003931`（vs `keep 0.836553`）；
  - `local`：`best_val_loss = 0.508660 ± 0.020269`，单种子验证集 `t=4` 默认解码 `0.844973 ± 0.009079`（vs `keep 0.839525`）。
- 全部 6 个权重在验证集 `t=4` 的输入敏感性均远超 `0.05` 门槛（`uniform`: `0.276–0.288`，`local`: `0.257–0.264`）。

### 全量 51 测试片段 / 18 作品基准对照（`seed=17`, D 指标口径）

- **`t0_copy_accuracy`（门槛 ≥ 0.99）**：`uniform = 1.0000`、`local = 1.0000`（**PASS**）
- **`input_sensitivity(t=4)`（门槛 > 0.05）**：`uniform = 0.4146`、`local = 0.1951`（**PASS**）
- **`recovers_better_at_light_than_heavy`**：全部 4 个单元 **PASS**
- **匹配条件重建音高准确率（C 端批处理核验，与 D 修正 `runner.py` 后的 `9470c6b` 全量结果一致）**：

| 档位 | `uniform\|uniform` (C核验 / D表) | 均匀 `keep` / `smooth` | `local\|local` (C核验 / D表) | 邻近 `keep` / `smooth` |
| :---: | :---: | :---: | :---: | :---: |
| `t=4` | **0.8428 / 0.8437** | 0.8273 / 0.8273 | **0.8544 / 0.8511** | 0.8281 / 0.8281 |
| `t=10` | **0.6374 / 0.6423** | 0.6108 / 0.6108 | **0.6684 / 0.6696** | 0.6334 / 0.6334 |
| `t=25` | **0.2861 / 0.2851** | 0.2679 / 0.2679 | **0.3593 / 0.3663** | 0.3127 / 0.3127 |
| `t=50` | **0.1018 / 0.0977** | 0.0709 / 0.0709 | **0.1071 / 0.1081** | 0.0664 / 0.0727 |
| `t=100` | **0.0719 / 0.0822** | 0.0271 / 0.0503 | **0.0785 / 0.0810** | 0.0279 / 0.0478 |
| `t=350` | **0.0791 / 0.0755** | 0.0269 / 0.0498 | **0.0785 / 0.0785** | 0.0279 / 0.0478 |

- **30 片段给定节奏生成对比**（原旧模型：`5.99 / 4.46` 半音）：
  - 真实片段：`mean_abs_int = 2.173`，`turns = 4.27`，`pitch_range = 10.63`，`distinct_pitches = 6.77`
  - `uniform_seed17` 生成：`mean_abs_int = 2.713`，`turns = 6.17`，`pitch_range = 9.50`，`distinct_pitches = 6.20`
  - `local_seed17` 生成：`mean_abs_int = 3.153`，`turns = 6.50`，`pitch_range = 10.77`，`distinct_pitches = 6.13`

> 注：此前向 D 反馈的 `runner.py` 第 597 行与第 496/506 行两处 Bug 已由 D 在 `origin/d-experiments` 提交 `9470c6b` 中采纳修复；D 同时按本说明补充了默认解码 vs 纯采样对照，两者确认作为报告主表的双口径。

## 从安装到三权重完整复现命令

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:     source .venv/bin/activate
python -m pip install -e ".[dev]"

python -m melody_diffusion.data.prepare --config configs/data.yaml
python -m melody_diffusion.data.audit --dataset data/processed/clips.jsonl --split data/splits/split_v1.json --out data/audits
python -m pytest -v

python -m melody_diffusion.train --config configs/train.yaml --process uniform --seed 17 --device cpu
python -m melody_diffusion.train --config configs/train.yaml --process local   --seed 17 --device cpu
python -m melody_diffusion.train --config configs/train.yaml --process uniform --seed 18 --device cpu
python -m melody_diffusion.train --config configs/train.yaml --process local   --seed 18 --device cpu
python -m melody_diffusion.train --config configs/train.yaml --process uniform --seed 19 --device cpu
python -m melody_diffusion.train --config configs/train.yaml --process local   --seed 19 --device cpu
```
