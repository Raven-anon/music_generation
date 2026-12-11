# 已知问题与待办事项（Agent C）

1. **给 D 的 `runner.py` 两个 Bug 反馈（来自联调实测）**：
   - `src/melody_diffusion/experiments/runner.py` 第 597 行：`light_level=light_t` 引用了未定义变量 `light_t`，运行 `--profile smoke` 或 `full` 会直接报 `NameError: name 'light_t' is not defined`（应改为 `levels[1]`，即轻噪声档位 `t=4`）。
   - `runner.py` 第 496 与 506 行：在交叉测试循环（`model_name != input_mech`）中，代码传入了 `process = processes[input_mech]` 与 `t_use`，而不是模型自身对应的反向过程 `processes[entry["process_name"]]` 及协议 D4 约定的验证集校准 `reverse_t`。在当前版本 `runner.py` 下交叉单元 `t=4` 略低于 `keep`（`0.8244 vs 0.8281`、`0.8207 vs 0.8273`），而两个匹配单元已**在全部分层档位 `t=4,10,25,50,100,350` 全面超越 `keep` 与 `smooth` 两条基线**。
2. **关于退火反向采样参数的说明**：为避免离散扩散 $t=1$ 时 `reverse_probs == p_x0` 在校准概率下对干净音符造成随机抽样侵蚀（即使精确贝叶斯二元 Oracle 在 `temp=1.0` 下也会从 `0.856` 跌至 `0.773`），`sample_reverse` 对两种机制统一采用线性退火温度（`temp_min=0.25` 到 `temp_max=0.80`）与末步 $t=1$ MAP 解码（`argmax_final_step=True`），同时在生成路径保留了 `0.88–0.93` 的跨种子多样性。该策略已在报告素材 `report_notes.md` 中如实写明。
3. **上游冻结状态说明**：截至本次训练完成，A 的 `split_v1.json` 仍标为 `draft_not_frozen`（等待 E 签署 10 段人工试听核查）；若后续 G1/G2 冻结导致数据或过程配置变更，须同步重训。
4. **分支与运行耗时提醒**：C 的代码继续保持在 `agent-c-model` 分支（不覆盖 D 在 `origin/agent-c` / `d-experiments` 的工作）。新网络为保障音高距离与上下文表征，单步 `B=1` CPU 推理约 `7.6 ms/step`；建议 D 在 CPU 上跑 51 片段全量实验时按 `(condition, level_t)` 做批量调用，或使用 CUDA GPU，否则单条 `B=1` 串行约需 60 分钟。
5. **PyYAML 版本说明**：`pyproject.toml` 使用 `PyYAML>=6.0.2`（Python 3.14 Windows 下安装 `6.0.4`），`music21==9.9.1` 与 `pytest==8.4.2` 保持严格锁定。
