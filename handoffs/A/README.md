# A 数据模块：可复核交接草案

状态：`ready_for_review`（代码与机器验收），`draft_not_frozen`（数据）。
不代表 G0/G1 已冻结，不替代 E 的对谱、试听和签字。学期项目只比较音高噪声；本模块不会生成节奏、训练、扩增或计算模型指标。

## 实际产物

- 固定 music21 9.9.1 和四个 Essen ABC 文件的 SHA-256。先预扫 1,476 条源记录，再查 485 条显式 4/4；477 条通过结构解析，排除 7 条实际为变拍或非 4/4、1 条延音链中途进入休止。
- 曲库家族号、整曲相对指纹、较丰富的窗口相对指纹和完全同一 64 格编码用于建组。相似或同名但证据不足的关系不直接合并；本草案暂隔离所涉属性不明或待复核的家族，共 12 个分组分量（涉及 13 条有可用窗口的记录）。人工复核队列有 7 对。不为凑数重叠切片。
- 固定种子 20261128，按家族选 120 个组，每组一首代表作。**299 段**：训练 84 组 / 207 段，验证 18 组 / 41 段，测试 18 组 / 51 段。
- 固定 4/4、4 小节、每拍 4 格，共 64 格；MIDI 48–84、37 个类别；REST=0，HOLD=1，起音=2+MIDI−48。输出实际 MIDI 48–79；不截音高。音符与休止来自原始乐谱时序；不足整小节的弱起保留在原文件，不进入切片。所有导出窗口的音符已落在格点上，不做有损四舍五入。缺少速度标识的窗口统一用 100 BPM，并写 `tempo_defaulted`；这不是还原乐曲表演速度。
- 18 个自动测试通过。299 段均通过 token 与拆分审计，已检查的家族、作品、完全相同 token、较丰富相对指纹均无跨集合重复。另从训练集选 10 首各一段，用独立的 music21 源谱延音合并对照音高、起音、时值，再导出 MusicXML 重新读取，10 段通过。人工试听和对谱仍待做。
- 两次从空目录生成，逐文件对比一致。只验证了所用软件版本和本次运行环境，未声称跨版本/设备记录逐字节一致。

## 接收方式

把 ZIP 里的 `configs/data.yaml`、`src/melody_diffusion/encoding.py`、`src/melody_diffusion/data/`、两个对应测试和 `handoffs/A/` 合入组仓库的开发分支。没有更改 C 拥有的 `pyproject.toml` 或依赖文件。请 C 把 music21/PyYAML 纳入其环境声明；下列 PYTHONPATH 方法在其包尚未配置时也可跑。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r handoffs/A/requirements-a.txt
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q tests/test_encoding.py tests/test_data_split.py
python -m melody_diffusion.data.prepare --config configs/data.yaml
python -m melody_diffusion.data.audit --dataset data/processed/clips.jsonl --split data/splits/split_v1.json --out data/audits
python -m melody_diffusion.data.review --data-dir data
```

生成目录必须为空且尚不存在；用 `--out` 指向新目录复跑，避免覆盖手头的数据。也可用 `--source-dir` 指定同一套校验通过的 ABC 文件。请勿把生成的 `data/` 原谱或 token 推入公开仓库；先看 `known_issues.md`。本 ZIP 不含曲库、token、谱面或音频。

## 给 B/C/D/E

- B：`vocabulary.json` 的 `K` 为 37，`REST/HOLD` 不进入 Q。起音 token 要减 2 才是 Q 的索引。
- C/D：`load_split(dataset_path, split_path, "train" | "validation" | "test")` 返回可索引的字典列表，可在自己的 collate 里转张量。检查数据 SHA-256；三份列表应为 207、41、51。CLI 生成 `clips.jsonl`、`vocabulary.json`、`split_v1.json` 及清单，它们不是已公开托管的数据。冻结需走组内验收。
- E：`data/audits/music_review_pending.csv` 是 10 个训练集片段的待核查清单，`musicxml_reimport.json` 是机器核对结果。获准后可用 `python -m melody_diffusion.data.review --data-dir data --private-preview-dir /path/to/new-private-dir` 在本地导出原始曲谱、解码乐谱和可播放 MIDI；对照确认后再记录个人签字，不用把预览提交公共仓库。
