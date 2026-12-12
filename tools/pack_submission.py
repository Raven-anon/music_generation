#!/usr/bin/env python3
"""打一个可提交的附件包：代码、配置、实验结果表与图、交接文档。

刻意不包含：原始曲库、token 数据、模型权重（这些按来源许可与体积约定不进附件或需单独确认）。
包里带 MANIFEST.sha256，收件人可以逐个校验。

用法：
    python tools/pack_submission.py                 # 默认包含逐条记录
    python tools/pack_submission.py --no-records    # 不包含 records.csv（13MB）
"""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DIRS = [
    "src",
    "configs",
    "tests",
    "tools",
    "docs",
    "handoffs",
    "artifacts/processes/candidate_k37",
    "results/experiments/full/figures",
]

FILES = [
    "README.md",
    "LICENSE",
    "pyproject.toml",
]

EXCLUDE_PARTS = {"__pycache__", ".git", ".venv", ".pytest_cache", ".DS_Store"}
EXCLUDE_SUFFIXES = {".pyc", ".pt", ".ckpt"}


def iter_paths(with_records=True):
    for name in FILES:
        p = ROOT / name
        if p.exists():
            yield p
    for rel in DIRS:
        base = ROOT / rel
        if not base.exists():
            continue
        if base.is_file():
            yield base
            continue
        for p in sorted(base.rglob("*")):
            if p.is_dir() or any(part in EXCLUDE_PARTS for part in p.parts):
                continue
            if p.suffix in EXCLUDE_SUFFIXES:
                continue
            yield p
    # 汇总表与单条记录分开处理
    tables = ROOT / "results/experiments/full"
    for p in sorted(tables.glob("*.csv")) + sorted(tables.glob("*.json")):
        yield p
    if with_records:
        rec = tables / "records.csv"
        if rec.exists():
            yield rec
    ablation = ROOT / "results/experiments/ablation"
    for p in sorted(ablation.glob("*.csv")) + sorted(ablation.glob("*.json")):
        yield p


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-records", action="store_true", help="不打包逐条记录 records.csv")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y%m%d")
    out = args.out or (ROOT / "dist" / f"melody-submission-{stamp}.zip")
    out.parent.mkdir(parents=True, exist_ok=True)

    paths = list(dict.fromkeys(iter_paths(with_records=not args.no_records)))
    manifest_lines = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            rel = p.relative_to(ROOT)
            z.write(p, rel.as_posix())
            manifest_lines.append(f"{sha256(p)}  {rel.as_posix()}")
        z.writestr("MANIFEST.sha256",
                   "sha256  文件\n" + "\n".join(sorted(manifest_lines)) + "\n")

    print(f"写出 {out}（{out.stat().st_size / 1e6:.1f} MB，{len(paths)} 个文件）")
    for p in paths:
        print("  ", p.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
