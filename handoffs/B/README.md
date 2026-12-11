# B 负责人交接包

状态为 **ready_for_review**。前向与后验模块可交给 C 集成，真实数据实验需在 A 冻结数据后运行。

| 接收人 | 本次交付 | 使用入口 |
| --- | --- | --- |
| C 模型 | 两份过程配置、行式转移矩阵、均匀终端先验、反向概率、最小示例 | `configs/process_*.yaml`、`src/melody_diffusion/processes/`、`handoffs/B/example.py` |
| D 实验 | 验证集选档、跨机制噪声映射、测试集前向损坏统计、两种横轴的曲线 | `python -m melody_diffusion.processes.forward` |
| E 报告 | 机制定义、公式、校准表、验收结果和解释边界 | `handoffs/B/report_notes.md`、`artifacts/processes/candidate_k37/schedule_calibration.csv` |

## 合并与试跑

将 `configs/`、`src/`、`tests/`、`artifacts/`、`handoffs/` 下的 B 文件按原相对路径并入团队仓库。B 代码没有自己的 `pyproject.toml`，由 C 维护团队依赖。独立试跑时在项目根目录把 `src` 放到 Python 导入路径。此次核心验证使用 Python 3.12、NumPy、PyYAML、pytest、Matplotlib。C 的训练接入另需 PyTorch。

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python handoffs/B/example.py
python -m pytest tests/test_processes.py tests/test_reverse_posterior.py
```

候选音域 MIDI 48–84 的两份矩阵位于 `artifacts/processes/candidate_k37/{uniform,local}/`。每个目录含 `metadata.json` 与 `matrices.npz`。阵列键为 `Q`、`Qbar`、`beta`、`terminal_prior`、`terminal_tv`。正式构建时须绑定 A 的冻结词表哈希。

`build_process(config, K)` 接收配置映射或 `ProcessConfig`。矩阵为 NumPy Float64，形状为 `[T+1,K,K]`，第 0 步为单位阵。采样支持 NumPy 或 PyTorch 张量及显式同设备随机数生成器。PyTorch 接口的验收状态见 `known_issues.md`。

```python
from melody_diffusion.processes import build_process, corrupt_tokens
from melody_diffusion.processes.bundle import read_config

process = build_process(read_config("configs/process_local.yaml"), K)
tokens_t = corrupt_tokens(process, tokens, timesteps, generator, onset_mask=onset_mask)
# 仅对起音位置取出音高 ID 和模型的 softmax 概率
previous_probs = process.reverse_probs(xt, p_x0, t)
```

`corrupt`、`step` 和 `reverse_probs` 使用从 0 开始的纯音高 ID。若传入批量 `[B,L]`，`[B]` 时间步代表逐序列时间；逐位置广播用 `[1,L]` 或完整 `[B,L]`。第 0 步可以前向调用，反向该步由 C 直接返回。直接采样用 `corrupt`，逐步轨迹用 `trajectory`，后者包含时间 0。生成时只读模板起音掩码及 REST/HOLD，全部起音使用已验证的均匀先验重抽。

## 用冻结数据跑正式前向实验

数据入口按 v1 约定读取。词表需提供整型 `pitch_min` 及 `pitch_max` 或 `K`。数据拆分支持顶层或 `splits` 内的 `train`、`validation`（也支持 `val`）、`test`，每段须含 `clip_ids`、`group_ids`。若拆分提供 `dataset_sha256`，会核对输入文件。词表、数据和拆分都以 A 冻结版为准，若 A 的最终字段约定不同，先同步适配。

以下命令面向团队仓库，等待 A 的正式数据。

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -m melody_diffusion.processes.calibrate --uniform-config configs/process_uniform.yaml --local-config configs/process_local.yaml --vocab data/processed/vocabulary.json --out artifacts/processes/schedule_calibration.csv --steps 100 200 300 350
python -m melody_diffusion.processes.build --config configs/process_uniform.yaml --vocab data/processed/vocabulary.json --out artifacts/processes/uniform
python -m melody_diffusion.processes.build --config configs/process_local.yaml --vocab data/processed/vocabulary.json --out artifacts/processes/local
python -m melody_diffusion.processes.validate --root artifacts/processes --out artifacts/processes/validation.json
python -m melody_diffusion.processes.forward --root artifacts/processes --dataset data/processed/clips.jsonl --split data/splits/split_v1.json --stage calibrate --calibration artifacts/processes/validation_forward/calibration.json --out artifacts/processes/validation_forward
python -m melody_diffusion.processes.forward --root artifacts/processes --dataset data/processed/clips.jsonl --split data/splits/split_v1.json --stage test --calibration artifacts/processes/validation_forward/calibration.json --out artifacts/processes/test_forward
```

冻结前核对选档、两种噪声映射残差和种子；测试命令校验已冻结的过程及数据哈希。若新音域下阈值未达标，先按更长的 T 候选校准并同步更新两份过程配置。D 可读取 `level_mapping.csv` 的标准化距离和两项残差，判定哪些跨机制档位匹配不佳。逐片段计数在 `sample_counts.csv`，可按曲调组做聚合。汇总表中的空值配有 `missing_reason`。合成示例的复跑命令和已执行记录见 `commands.txt`。
