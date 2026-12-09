#!/usr/bin/env python3
"""一键复核 A 的数据交付：能不能复现、哈希对不对、有没有跨集合泄漏、乐谱往返对不对。

用法（在仓库根目录）：
    .venv/bin/python tools/verify_a_data.py              # 完整复跑（约 1 分钟）
    .venv/bin/python tools/verify_a_data.py --no-rebuild # 复用已有 data_a_check/
    .venv/bin/python tools/verify_a_data.py --json       # 机器可读

它做 7 道检查，每道打印 PASS / FAIL。任何一道 FAIL 就以非零码退出。
最后会明确列出“本工具证明不了什么”，避免把自动检查当成人工验收。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

PINNED = {
    "erk5.abc": "223bd3e856b4bf61611c9f128b23019bb0f85f87c2d9759cc650a91cdc5ce50a",
    "erk10.abc": "17e8c80c24cd274d8b76ca62b07020caedb350f4417db11e8ba078208cfbd03e",
    "erk20.abc": "318244ab4c90d54a8f8b33fbf8263dd4a5e4bebf982a10e12b83f63444e10ee5",
    "boehme10.abc": "aed0d90d8ecb79a59599857474b02ba4cd880301d0ac2a7adb7ccc4add934cbb",
}

RESULTS: list[dict] = []


def gate(name: str):
    def wrap(fn):
        def run(*a, **kw):
            try:
                detail = fn(*a, **kw)
                RESULTS.append({"gate": name, "status": "PASS", "detail": detail})
                print(f"  [PASS] {name}")
                if detail:
                    for line in str(detail).splitlines():
                        print(f"         {line}")
                return detail
            except Exception as exc:  # noqa: BLE001
                RESULTS.append({"gate": name, "status": "FAIL", "detail": f"{type(exc).__name__}: {exc}"})
                print(f"  [FAIL] {name} -> {type(exc).__name__}: {exc}")
                return None
        return run
    return wrap


# ---------------------------------------------------------------- 各道检查

@gate("G0 依赖版本")
def g0():
    import music21
    import pytest
    import yaml  # noqa: F401
    if music21.__version__ != "9.9.1":
        raise AssertionError(f"music21 {music21.__version__} != 9.9.1（解析器版本已冻结）")
    return f"python {sys.version.split()[0]} | music21 {music21.__version__} | pytest {pytest.__version__}"


@gate("G1 源文件哈希")
def g1():
    import music21
    base = Path(music21.__file__).parent / "corpus" / "essenFolksong"
    bad = []
    for name, want in PINNED.items():
        p = base / name
        if not p.exists():
            bad.append(f"{name}: 缺失")
            continue
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != want:
            bad.append(f"{name}: {got[:16]} != {want[:16]}")
    if bad:
        raise AssertionError("; ".join(bad))
    return f"4 个 Essen ABC 文件与冻结哈希一致（{base}）"


@gate("G2 单元测试")
def g2():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"],
                       cwd=ROOT, capture_output=True, text=True,
                       env={**__import__("os").environ, "PYTHONPATH": str(SRC)})
    tail = (r.stdout or r.stderr).strip().splitlines()[-1]
    if r.returncode != 0:
        raise AssertionError(tail)
    return tail


@gate("G3 从零复现数据集")
def g3(data_dir: Path | None, no_rebuild: bool):
    attested = json.loads((ROOT / "handoffs/A/acceptance.json").read_text())
    if no_rebuild:
        target = data_dir or (ROOT / "data_a_check")
        if not (target / "processed" / "clips.jsonl").exists():
            raise AssertionError(f"{target} 里没有 clips.jsonl；去掉 --no-rebuild 先复跑")
        return f"复用 {target.name}（未重跑 prepare）"
    from melody_diffusion.data import prepare as prep
    cfg = prep.load_config(ROOT / "configs" / "data.yaml")
    import music21
    source = Path(music21.__file__).parent / "corpus" / "essenFolksong"
    tmp = Path(tempfile.mkdtemp(prefix="verify-a-", dir=ROOT))
    stage = tmp / "data"
    stage.mkdir()
    prep.prepare(cfg, source, stage)
    raw = (stage / "processed" / "clips.jsonl").read_bytes()
    vocab = (stage / "processed" / "vocabulary.json").read_bytes()
    ds, vs = hashlib.sha256(raw).hexdigest(), hashlib.sha256(vocab).hexdigest()
    if ds != attested["dataset_sha256"]:
        raise AssertionError(f"数据哈希不一致: {ds} != {attested['dataset_sha256']}")
    if vs != attested["vocabulary_sha256"]:
        raise AssertionError(f"词表哈希不一致: {vs} != {attested['vocabulary_sha256']}")
    dest = data_dir or (ROOT / "data_a_check")
    if dest.exists():
        import shutil
        shutil.rmtree(dest)
    import shutil
    shutil.move(str(stage), str(dest))
    import shutil as _s
    _s.rmtree(tmp, ignore_errors=True)
    return (f"逐字节一致，dataset_sha256={ds[:16]}…  vocab_sha256={vs[:16]}…\n"
            f"已落到 {dest.relative_to(ROOT)}/")


@gate("G4 官方审计（token/拆分/哈希）")
def g4(data_dir: Path):
    from melody_diffusion.data.audit import verify
    rep = verify(data_dir / "processed" / "clips.jsonl", data_dir / "splits" / "split_v1.json")
    sizes = rep["sizes"]
    return (f"{rep['checked_clip_count']} 段 | 训练 {sizes['train']['clips']}/"
            f"{sizes['train']['groups']} 组 | 验证 {sizes['validation']['clips']} | "
            f"测试 {sizes['test']['clips']}/{sizes['test']['groups']} 组 | "
            f"跨集合泄漏 {sum(rep['cross_partition'].values())}")


@gate("G5 独立泄漏检查（不复用 A 的代码）")
def g5(data_dir: Path):
    clips = [json.loads(line) for line in (data_dir / "processed" / "clips.jsonl").read_text().splitlines()]
    spec = json.loads((data_dir / "splits" / "split_v1.json").read_text())
    part = {}
    for name, body in spec["splits"].items():
        for cid in body["clip_ids"]:
            if cid in part:
                raise AssertionError(f"{cid} 同时出现在 {part[cid]} 和 {name}")
            part[cid] = name
    if len(part) != len(clips):
        raise AssertionError(f"拆分表 {len(part)} 段 != 数据 {len(clips)} 段")

    def onset_sig(c):
        ons = [t for t in c["tokens"] if t >= 2]
        return tuple(t - ons[0] for t in ons) if ons else None

    keys = {
        "group": lambda c: c["group_id"],
        "piece": lambda c: c["piece_id"],
        "token 完全相同": lambda c: tuple(c["tokens"]),
        "起音轮廓（以首音归零）": onset_sig,
    }
    lines = []
    for label, fn in keys.items():
        seen = defaultdict(set)
        for c in clips:
            k = fn(c)
            if k is not None:
                seen[k].add(part[c["clip_id"]])
        bad = {k: v for k, v in seen.items() if len(v) > 1}
        if bad:
            raise AssertionError(f"{label} 有 {len(bad)} 处跨集合")
        lines.append(f"{label}: 跨集合 0")
    return "\n".join(lines)


@gate("G6 源谱对齐 + MusicXML 往返（10 段）")
def g6(data_dir: Path):
    from melody_diffusion.data.prepare import out_json
    from melody_diffusion.data.review import verify
    rep = verify(data_dir)
    # A 的交接文档引用了这个文件但没交付；这里顺手补上，作为可复核的证据落盘。
    out_json(data_dir / "audits" / "musicxml_reimport.json", rep)
    return (f"{rep['checked']} 段：原曲音高/起音/时值一致，且导出 MusicXML 重新读取后一致\n"
            f"证据已写入 {(data_dir / 'audits' / 'musicxml_reimport.json').relative_to(ROOT)}")


@gate("G7 数据画像（D 的实验设计输入）")
def g7(data_dir: Path):
    clips = [json.loads(line) for line in (data_dir / "processed" / "clips.jsonl").read_text().splitlines()]
    spec = json.loads((data_dir / "splits" / "split_v1.json").read_text())
    test_ids = set(spec["splits"]["test"]["clip_ids"])

    def buckets(rows):
        out = Counter()
        total = 0
        for c in rows:
            run = []
            for t in c["tokens"] + [0]:
                if t >= 2:
                    run.append(t)
                elif t == 0 and run:
                    for a, b in zip(run, run[1:]):
                        m = abs(b - a)
                        out["0-2" if m <= 2 else "3-5" if m <= 5 else "6+"] += 1
                        total += 1
                    run = []
        return out, total

    all_b, all_n = buckets(clips)
    test_b, test_n = buckets([c for c in clips if c["clip_id"] in test_ids])
    flags = Counter(f for c in clips for f in c["flags"])
    return (
        f"片段 {len(clips)} | 作品 {len({c['piece_id'] for c in clips})} | "
        f"组 {len({c['group_id'] for c in clips})}\n"
        f"全量音程 {all_n}: 0-2 {all_b['0-2']/all_n:.1%} / 3-5 {all_b['3-5']/all_n:.1%} / "
        f"6+ {all_b['6+']/all_n:.1%}\n"
        f"测试集音程 {test_n}: 6+ 只有 {test_b['6+']} 条  <-- 大跳结论的样本量风险\n"
        f"标记 {dict(flags)}"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--no-rebuild", action="store_true", help="不重跑 prepare，直接用已有数据")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    print("=== 复核 A 的数据交付 ===")
    g0()
    g1()
    g2()
    data_dir = args.data_dir or (ROOT / "data_a_check")
    if g3(data_dir, args.no_rebuild) is None:
        print("\n复现失败，后续检查跳过。")
        return _finish(args)
    g4(data_dir)
    g5(data_dir)
    g6(data_dir)
    g7(data_dir)

    print("\n=== 本工具证明不了的事（必须由人做） ===")
    print("  1. 听感和对谱：机器只证明“数字与源谱一致”，不证明“听起来像这首曲子”。")
    print("  2. 近似重复：只证明已确认的组号和指纹没跨集合；未标记的远距离变体仍可能存在。")
    print("  3. 数据许可：Essen 曲库授权状态不明，公开分发原谱/token 前必须组内确认。")
    return _finish(args)


def _finish(args):
    fails = [r for r in RESULTS if r["status"] == "FAIL"]
    print("\n" + ("全部通过 " if not fails else "存在失败 ") + f"({len(RESULTS) - len(fails)}/{len(RESULTS)})")
    if args.json:
        print(json.dumps(RESULTS, ensure_ascii=False, indent=2))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
