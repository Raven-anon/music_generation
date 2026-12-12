"""从逐条记录里挑典型成功、明显失败、被过度平滑三类案例（任务书 D1）。

判据写死在这里，报告里要照抄：
- 明显失败：模型比同输入的原样保留低 0.05 以上；
- 过度平滑：原曲 6 半音以上的音程中，至少一半被改到 6 半音以下；
- 成功案例：比原样保留高 0.15 以上（只看相对改善，不看绝对准确率，
  否则中高噪声档的真实进步会被绝对阈值筛掉）。
只用于筛候选，最终案例要 D 与 E 一起看乐谱听音频确定。
"""
from __future__ import annotations

import ast
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from melody_diffusion.metrics import interval_pairs, pitch_accuracy

LEVELS_DEFAULT = (4, 10, 25)


def parse_tokens(text):
    return ast.literal_eval(text)


def _leap_stats(gt_tokens, pred_tokens, pitch_min):
    """原曲大跳被“改平”的比例。"""
    pred_pitch = {i: pitch_min + t - 2 for i, t in enumerate(pred_tokens) if t >= 2}
    total = flattened = 0
    for a, b, gt_int in interval_pairs(gt_tokens, pitch_min):
        if abs(gt_int) < 6:
            continue
        total += 1
        if a in pred_pitch and b in pred_pitch:
            if abs(pred_pitch[b] - pred_pitch[a]) < 6:
                flattened += 1
    return total, flattened


def select_cases(saved_dir, config_path="configs/experiments.yaml",
                 pitch_min=48, levels=LEVELS_DEFAULT):
    out = Path(saved_dir)
    with (out / "records.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    model_preds = defaultdict(list)
    keep_acc = {}
    gt_by_clip = {}
    for r in rows:
        level = int(r["level_t"])
        if level not in levels:
            continue
        clip_id = r["clip_id"]
        if r["condition"] == "matched":
            model_preds[(r["model"], level, clip_id)].append(parse_tokens(r["pred_tokens"]))
        elif r["condition"] == "baseline" and r["model"] == "baseline_keep":
            keep_acc[(level, clip_id)] = float(r["pitch_accuracy"])

    # 原曲直接从数据文件读，不从记录里反推
    from melody_diffusion.experiments.runner import load_clips, load_config
    cfg = load_config(config_path)
    data, _ = load_clips(cfg)
    piece_of = {}
    for name in ("train", "validation", "test"):
        for clip in data[name]:
            gt_by_clip[clip["clip_id"]] = clip["tokens"]
            piece_of[clip["clip_id"]] = clip["piece_id"]

    out_rows = []
    for (model, level, clip_id), preds in model_preds.items():
        gt = gt_by_clip.get(clip_id)
        if gt is None or (level, clip_id) not in keep_acc:
            continue
        accs = [pitch_accuracy(gt, p, pitch_min)["rate"] or 0.0 for p in preds]
        model_acc = mean(accs)
        base = keep_acc[(level, clip_id)]
        total, flat = _leap_stats(gt, preds[0], pitch_min)
        out_rows.append({
            "category": "",
            "model": model,
            "level_t": level,
            "clip_id": clip_id,
            "piece_id": piece_of.get(clip_id, ""),
            "model_acc": round(model_acc, 4),
            "keep_acc": round(base, 4),
            "delta": round(model_acc - base, 4),
            "leaps_total": total,
            "leaps_flattened": flat,
        })

    for row in out_rows:
        if row["delta"] <= -0.05:
            row["category"] = "明显失败"
        elif row["leaps_total"] and row["leaps_flattened"] / row["leaps_total"] >= 0.5:
            row["category"] = "过度平滑"
        elif row["delta"] >= 0.15:
            row["category"] = "成功案例"
        else:
            row["category"] = "其他"
    out_rows.sort(key=lambda r: (r["category"], -abs(r["delta"])))
    return out_rows


def write_cases(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["category", "model", "level_t", "clip_id", "piece_id",
              "model_acc", "keep_acc", "delta", "leaps_total", "leaps_flattened"]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in fields})
