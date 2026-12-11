"""D 角色实验总控：加噪 -> 反采样 -> 指标 -> 汇总 -> 表与图。

对应任务书 C1–C4：
- C1 匹配测试（按真实时间步）与跨机制测试（档位由验证集校准后冻结）；
- C2 两条基线处理完全相同的损坏输入；
- C3 给定节奏的生成，与节奏条件匹配的真实片段比较；
- C4 逐片段记录可追溯字段，先片段内汇总再汇总到作品。

所有随机性都来自显式种子，任何一条结果都能用记录里的种子重跑。
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import yaml

from melody_diffusion.experiments import design
from melody_diffusion.experiments.baselines import keep_input, median_smooth, select_window
from melody_diffusion.metrics import (
    evaluate,
    interval_distribution,
    onset_positions,
    segments,
    turn_positions,
)

METRIC_VERSION = "a3-v1"


def stable_seed(*parts):
    """跨进程稳定的整数种子；内置 hash() 受 PYTHONHASHSEED 影响，不能用于复现。"""
    text = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "big")
SCHEMA_VERSION = "1.0"


# ------------------------------------------------------------------ 配置与数据

def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if cfg.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("实验配置版本不匹配")
    return cfg


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_clips(cfg):
    from melody_diffusion.data import load_split
    dataset, split = Path(cfg["dataset_path"]), Path(cfg["split_path"])
    out = {}
    for name in ("train", "validation", "test"):
        out[name] = load_split(dataset, split, name)
    spec = json.loads(split.read_bytes())
    return out, spec


def _profile(cfg, profile):
    p = cfg["profiles"][profile]
    return {
        "n_test_clips": int(p["n_test_clips"]),
        "forward_seeds": [int(x) for x in p["forward_seeds"]],
        "sample_seeds": [int(x) for x in p["sample_seeds"]],
        "generation_clips": int(p["generation_clips"]),
    }


# ------------------------------------------------------------------ 加噪

def corrupt_tokens(process, tokens, t, seed):
    from melody_diffusion.processes import corrupt_tokens as _corrupt
    arr = np.asarray(tokens, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    return [int(x) for x in _corrupt(process, arr, int(t), rng, onset_mask=arr >= 2)]


def build_damage_table(processes, val_clips, grid, pitch_min):
    """在验证集上统计每个时间步的平均损坏，用于图 1 和跨机制校准。"""
    table = {}
    for mech, process in processes.items():
        rows = {}
        for t in grid:
            samples = []
            for i, clip in enumerate(val_clips):
                noisy = corrupt_tokens(process, clip["tokens"], t, 7000 + i)
                samples.append(design.damage_stats(clip["tokens"], noisy, pitch_min))
            rows[t] = {
                key: mean(s[key] for s in samples)
                for key in design.STAT_KEYS
            }
        table[mech] = rows
    return table


# ------------------------------------------------------------------ 采样

def _load_models(cfg, device):
    import torch
    from melody_diffusion.sample import load_checkpoint

    models = {}
    for mech, spec in cfg["checkpoints"].items():
        path = Path(spec["path"])
        if not path.exists():
            raise FileNotFoundError(f"找不到权重 {path}；请先按 handoffs/C 的训练命令重跑")
        model, ckpt = load_checkpoint(path, torch.device(device))
        models[mech] = {
            "model": model,
            "checkpoint": str(path),
            "checkpoint_sha256": sha256_file(path),
            "run_id": ckpt.get("run_id", path.parent.name),
            "process_name": str(ckpt["process_name"]),
            "process_config_path": ckpt.get("process_config_path"),
            "process_config_sha256": ckpt.get("process_config_sha256"),
        }
    return models


def _sample_reconstruction(model_entry, process, input_tokens, t, seed, device):
    import torch
    from melody_diffusion.sample import sample_reverse
    from melody_diffusion.train import make_generator

    gen = make_generator(int(seed), torch.device(device))
    x = torch.tensor(input_tokens, dtype=torch.long, device=device)
    with torch.no_grad():
        out = sample_reverse(model_entry["model"], process, x, int(t), gen)
    return [int(v) for v in out.detach().cpu().tolist()]


def _sample_generation(model_entry, process, template_tokens, seed, device):
    import torch
    from melody_diffusion.sample import sample_generate
    from melody_diffusion.train import make_generator

    gen = make_generator(int(seed), torch.device(device))
    x = torch.tensor(template_tokens, dtype=torch.long, device=device)
    with torch.no_grad():
        out = sample_generate(model_entry["model"], process, x, gen)
    return [int(v) for v in out.detach().cpu().tolist()]


# ------------------------------------------------------------------ 打分与汇总

def _f1(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    if precision and recall:
        return 2 * precision * recall / (precision + recall)
    return 0.0 if (tp + fp + fn) else None


def score_prediction(gt_tokens, pred_tokens, pitch_min):
    r = evaluate(gt_tokens, pred_tokens, pitch_min)
    turn = r["turn"]
    return {
        "pitch_accuracy": r["pitch_accuracy"]["rate"],
        "pitch_correct": r["pitch_accuracy"]["correct"],
        "pitch_total": r["pitch_accuracy"]["total"],
        "direction_accuracy": r["direction"]["rate"],
        "turn_f1": _f1(turn["tp"], turn["fp"], turn["fn"]),
        "turn_tp": turn["tp"],
        "turn_fp": turn["fp"],
        "turn_fn": turn["fn"],
        "grouped_0_2": r["grouped"]["0-2"]["rate"],
        "grouped_3_5": r["grouped"]["3-5"]["rate"],
        "grouped_6plus": r["grouped"]["6+"]["rate"],
        "grouped_6plus_total": r["grouped"]["6+"]["total"],
    }


def _clip_then_piece_mean(rows, field):
    """先在片段内平均（跨种子），再按作品平均，最后跨作品平均。

    避免把同曲切片或重复采样当成独立作品扩大样本量（任务书 C4）。
    """
    by_clip = defaultdict(list)
    for r in rows:
        if r.get(field) is None:
            continue
        by_clip[(r["clip_id"], r["piece_id"])].append(r[field])
    if not by_clip:
        return None, None, None
    clip_means = defaultdict(list)
    for (clip_id, piece_id), vals in by_clip.items():
        clip_means[piece_id].append(mean(vals))
    piece_means = [mean(v) for v in clip_means.values()]
    return mean(piece_means), min(piece_means), max(piece_means)


def baseline_record(clip, noisy, stats, name, pred, input_mech, t_ref, fseed, pitch_min):
    """构造一条基线记录；run 与 rebuild_baselines 共用，保证字段一致。"""
    rec = {
        "sample_id": f"{clip['clip_id']}|{name}|{input_mech}|{t_ref}|{fseed}",
        "clip_id": clip["clip_id"],
        "group_id": clip["group_id"],
        "piece_id": clip["piece_id"],
        "forward_seed": fseed,
        "sample_seed": -1,
        "reverse_t": 0,
        "input_t": None,
        "damage_changed_fraction": stats["changed_fraction"],
        "damage_mean_abs_shift": stats["mean_abs_shift"],
        "damage_direction": stats["direction_damage"],
        "checkpoint_sha256": None,
        "checkpoint": None,
        "run_id": name,
        "input_tokens": noisy,
        "condition": "baseline",
        "model": name,
        "input_mechanism": input_mech,
        "level_t": t_ref,
        "metric_version": METRIC_VERSION,
    }
    rec.update(score_prediction(clip["tokens"], pred, pitch_min))
    rec["pred_tokens"] = pred
    return rec


def compute_window_table(cfg, processes, levels, local_levels, val_clips, pitch_min):
    """基线二的窗口：只在验证集上逐机制逐档位选择。"""
    from melody_diffusion.metrics import pitch_accuracy

    def _score(pred, gt):
        return pitch_accuracy(gt, pred, pitch_min)["rate"] or 0.0

    val_gt = [c["tokens"] for c in val_clips]
    table = {}
    for mech, process in processes.items():
        mech_levels = levels if mech == "uniform" else local_levels
        for t_ref, t_use in zip(levels, mech_levels):
            corrupted = [corrupt_tokens(process, clip["tokens"], t_use, 9100 + i)
                         for i, clip in enumerate(val_clips)]
            table[f"{mech}|{t_ref}"] = select_window(
                val_gt, corrupted, cfg["baseline_window_grid"], _score, pitch_min)
    return table


def verify_baseline_pairing(records):
    """检查基线与模型确实吃的是同一份损坏输入（任务书 C2）。

    同一个 (输入机制, 参考档位, 前向种子, 片段) 下，所有条件的 input_tokens 必须一致。
    """
    groups = defaultdict(set)
    for r in records:
        key = (r["input_mechanism"], r["level_t"], r["forward_seed"], r["clip_id"])
        groups[key].add(tuple(r["input_tokens"]))
    bad = {k: v for k, v in groups.items() if len(v) > 1}
    if bad:
        sample = next(iter(bad))
        raise AssertionError(f"基线与模型的损坏输入不一致：{len(bad)} 处，例如 {sample}")
    return len(groups)


def summarise(rows, group_keys=("condition", "model", "input_mechanism", "level_t")):
    """按条件分组汇总，返回每组的作品级均值与范围。"""
    cells = defaultdict(list)
    for r in rows:
        cells[tuple(r[k] for k in group_keys)].append(r)
    out = []
    for key, group in sorted(cells.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        entry = dict(zip(group_keys, key))
        entry["n_clips"] = len({r["clip_id"] for r in group})
        entry["n_pieces"] = len({r["piece_id"] for r in group})
        entry["n_records"] = len(group)
        for field in ("pitch_accuracy", "direction_accuracy", "turn_f1",
                      "grouped_0_2", "grouped_3_5", "grouped_6plus"):
            m, lo, hi = _clip_then_piece_mean(group, field)
            entry[field] = m
            entry[field + "_piece_min"] = lo
            entry[field + "_piece_max"] = hi
        entry["grouped_6plus_total"] = sum(
            int(r.get("grouped_6plus_total") or 0) for r in group)
        entry["damage_changed_fraction"] = mean(
            r["damage_changed_fraction"] for r in group)
        entry["damage_mean_abs_shift"] = mean(
            r["damage_mean_abs_shift"] for r in group)
        out.append(entry)
    return out


def write_csv(path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = fieldnames or list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


# ------------------------------------------------------------------ 模型验收门槛

def input_sensitivity(models, processes, clips, level, device, sample_seed=0):
    """同一采样种子、两份不同的损坏输入，输出必须不同。

    模型若忽略输入，会把两次重建都收敛到同一分布，给定种子后输出完全一致。
    这比“准确率低”更直接：它说明模型根本没在使用输入信息。
    """
    out = {}
    for name, entry in models.items():
        process = processes[entry["process_name"]]
        diff = total = 0
        for i, clip in enumerate(clips):
            a = corrupt_tokens(process, clip["tokens"], level, 40_000 + i)
            b = corrupt_tokens(process, clip["tokens"], level, 50_000 + i)
            if a == b:
                continue
            pa = _sample_reconstruction(entry, process, a, level, sample_seed, device)
            pb = _sample_reconstruction(entry, process, b, level, sample_seed, device)
            mask = [t >= 2 for t in clip["tokens"]]
            diff += sum(1 for x, y, m in zip(pa, pb, mask) if m and x != y)
            total += sum(mask)
        out[name] = diff / total if total else None
    return {
        "per_model": out,
        "threshold": 0.05,
        "passed": bool(out) and all(v is not None and v > 0.05 for v in out.values()),
        "note": "两份不同损坏输入在同一采样种子下的输出差异比例；接近 0 说明模型忽略输入。",
    }


def acceptance_gates(models, processes, train_clips, summaries, pitch_min,
                     test_clips=None, light_level=None, device="cpu"):
    """正式跑矩阵之前必须满足的条件。

    1. t=0 复现：给干净输入、时间步 0，模型至少要能复制输入（训练集上）；
    2. 轻噪声下优于“原样保留”：模型重建的音高准确率必须高于基线一；
    3. 时间步要起作用：最轻档位的恢复率必须高于最重档位。
    """
    import torch

    gates = {}

    # 门槛 1：t=0 复制能力
    copy = {}
    for mech, entry in models.items():
        model = entry["model"]
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for clip in train_clips:
                toks = torch.tensor(clip["tokens"], dtype=torch.long).unsqueeze(0)
                mask = toks >= 2
                logits = model(toks, torch.zeros(1, dtype=torch.long), mask)
                pred = logits[0][mask[0]].argmax(-1)
                gold = (toks[0][mask[0]] - 2)
                correct += int((pred == gold).sum())
                total += int(gold.numel())
        copy[mech] = correct / total if total else None
    gates["t0_copy_accuracy"] = {
        "value": copy,
        "threshold": 0.99,
        "passed": all(v is not None and v >= 0.99 for v in copy.values()),
        "note": "干净输入下模型至少应能复制输入；远低于 1 说明模型没有学会看输入。",
    }

    # 门槛 2/3：与基线比较、时间步有效性
    def cell(model, mech, level, condition):
        for row in summaries:
            if (row["condition"] == condition and row["model"] == model
                    and row["input_mechanism"] == mech and row["level_t"] == level):
                return row
        return None

    levels = sorted({r["level_t"] for r in summaries if r["level_t"] > 0})
    light, heavy = (levels[0], levels[-1]) if levels else (None, None)
    beats, monotone = {}, {}
    for mech_entry in models:
        for input_mech in processes:
            cond = "matched" if mech_entry == input_mech else "cross"
            lo = cell(mech_entry, input_mech, light, cond)
            hi = cell(mech_entry, input_mech, heavy, cond)
            base = cell("baseline_keep", input_mech, light, "baseline")
            beats[f"{mech_entry}|{input_mech}"] = {
                "model": lo["pitch_accuracy"] if lo else None,
                "baseline_keep": base["pitch_accuracy"] if base else None,
                "passed": bool(lo and base and lo["pitch_accuracy"] > base["pitch_accuracy"]),
            }
            monotone[f"{mech_entry}|{input_mech}"] = {
                "light": lo["pitch_accuracy"] if lo else None,
                "heavy": hi["pitch_accuracy"] if hi else None,
                "passed": bool(lo and hi and lo["pitch_accuracy"] > hi["pitch_accuracy"]),
            }
    gates["beats_keep_baseline_at_lightest"] = {
        "per_cell": beats,
        "passed": all(v["passed"] for v in beats.values()) if beats else False,
    }
    gates["recovers_better_at_light_than_heavy"] = {
        "per_cell": monotone,
        "passed": all(v["passed"] for v in monotone.values()) if monotone else False,
    }
    if test_clips:
        gates["input_sensitivity"] = input_sensitivity(
            models, processes, test_clips[:3], int(light_level or light), device)

    gates["all_passed"] = all(g["passed"] for g in gates.values() if "passed" in g)
    return gates


# ------------------------------------------------------------------ 主流程

def run(config_path, profile="smoke", device="cpu", out_dir=None, verbose=True):
    import torch

    from melody_diffusion.processes.bundle import load_pair
    from melody_diffusion.experiments.report import make_figures

    started = time.time()
    cfg = load_config(config_path)
    prof = _profile(cfg, profile)
    data, spec = load_clips(cfg)
    pitch_min = int(json.loads(Path(cfg["vocabulary_path"]).read_bytes())["pitch_min"])

    procs = load_pair(cfg["process_root"])
    processes = {name: procs[name][0] for name in procs}
    models = _load_models(cfg, device)

    t_max = int(processes["uniform"].Q.shape[0] - 1)
    # C1：6 个覆盖轻到重的档位 + 不加噪的检查点（t=0）
    levels = sorted({0} | {int(x) for x in cfg["levels"] if 0 < int(x) <= t_max})
    vocab = json.loads(Path(cfg["vocabulary_path"]).read_bytes())

    out = Path(out_dir or cfg["out_dir"]) / profile
    out.mkdir(parents=True, exist_ok=True)

    val_clips = data["validation"]
    test_clips = data["test"][: prof["n_test_clips"]]
    train_clips = data["train"][: cfg.get("gate_train_clips", 40)]

    # --- 图 1 的输入：验证集损坏曲线 + 跨机制校准
    # 校准用较密的时间步网格，避免只在 7 个点上最近邻导致映射粗糙
    step = int(cfg.get("calibration_step", 10))
    grid = sorted(set(range(0, t_max + 1, step)) | set(levels) | {t_max})
    damage = build_damage_table(processes, val_clips, grid, pitch_min)
    calibration = design.calibrate_cross_mapping(
        {k: damage[k] for k in ("uniform", "local")}, levels)
    write_json(out / "cross_calibration.json", calibration)
    local_levels = [calibration["mapping"][str(t)] for t in levels]

    # --- 基线二的窗口只在验证集选，逐档位、逐机制各选一次
    # 只选一个全局窗口时，轻度噪声下最优往往是 0（不平滑），基线就退化成“原样保留”；
    # 按档位分别选才让这条基线在每个噪声等级上都真的做事。
    window_table = compute_window_table(cfg, processes, levels, local_levels,
                                        val_clips, pitch_min)
    write_json(out / "baseline_window.json", {
        "selected_on": "validation",
        "grid": cfg["baseline_window_grid"],
        "per_mechanism_level": window_table,
        "note": "键为 机制|参考档位；每个档位单独选窗口，避免全局选成 0 而退化。",
    })

    # --- 主实验
    records = []
    predictions_dir = out / "predictions"
    predictions_dir.mkdir(exist_ok=True)

    def emit(rec, pred, gt, condition, model_name, input_mech, level):
        rec.update(
            condition=condition,
            model=model_name,
            input_mechanism=input_mech,
            level_t=level,
            metric_version=METRIC_VERSION,
        )
        rec.update(score_prediction(gt, pred, pitch_min))
        rec["pred_tokens"] = pred
        records.append(rec)

    for model_name in models:
        entry = models[model_name]
        for input_mech in processes:
            process = processes[input_mech]
            condition = "matched" if model_name == input_mech else "cross"
            mech_levels = levels if input_mech == "uniform" else local_levels
            for t_ref, t_use in zip(levels, mech_levels):
                for fseed in prof["forward_seeds"]:
                    for clip in test_clips:
                        noisy = corrupt_tokens(process, clip["tokens"], t_use,
                                               10_000 + 17 * fseed + stable_seed(clip["clip_id"]) % 997)
                        stats = design.damage_stats(clip["tokens"], noisy, pitch_min)
                        for sseed in prof["sample_seeds"]:
                            pred = _sample_reconstruction(entry, process, noisy,
                                                          t_use, 20_000 + sseed, device)
                            emit(
                                {
                                    "sample_id": f"{clip['clip_id']}|{model_name}|{input_mech}|{t_ref}|{fseed}|{sseed}",
                                    "clip_id": clip["clip_id"],
                                    "group_id": clip["group_id"],
                                    "piece_id": clip["piece_id"],
                                    "forward_seed": fseed,
                                    "sample_seed": sseed,
                                    "reverse_t": t_use,
                                    "input_t": t_use,
                                    "damage_changed_fraction": stats["changed_fraction"],
                                    "damage_mean_abs_shift": stats["mean_abs_shift"],
                                    "damage_direction": stats["direction_damage"],
                                    "checkpoint_sha256": entry["checkpoint_sha256"],
                                    "checkpoint": entry["checkpoint"],
                                    "run_id": entry["run_id"],
                                    "input_tokens": noisy,
                                },
                                pred, clip["tokens"], condition, model_name, input_mech, t_ref)
                if verbose:
                    print(f"  {model_name}<-{input_mech} t_ref={t_ref} (t_use={t_use}) 完成", flush=True)

    # --- 两条基线：必须与模型处理完全相同的损坏输入（任务书 C2），
    # 所以这里按同一个前向种子重新生成一遍，种子公式与模型那段保持一致。
    for input_mech in processes:
        process = processes[input_mech]
        mech_levels = levels if input_mech == "uniform" else local_levels
        for t_ref, t_use in zip(levels, mech_levels):
            for fseed in prof["forward_seeds"]:
                for clip in test_clips:
                    noisy = corrupt_tokens(process, clip["tokens"], t_use,
                                           10_000 + 17 * fseed + stable_seed(clip["clip_id"]) % 997)
                    stats = design.damage_stats(clip["tokens"], noisy, pitch_min)
                    w = window_table[f"{input_mech}|{t_ref}"]["window"]
                    for name, pred in (
                        ("baseline_keep", keep_input(noisy)),
                        ("baseline_smooth", median_smooth(noisy, w, pitch_min)),
                    ):
                        records.append(baseline_record(
                            clip, noisy, stats, name, pred, input_mech, t_ref,
                            fseed, pitch_min))

    pairing_groups = verify_baseline_pairing(records)
    summaries = summarise(records)

    # --- 生成实验（C3）
    generation = []
    gen_clips = data["test"][: prof["generation_clips"]]
    for model_name, entry in models.items():
        process = processes[entry["process_name"]]
        for i, clip in enumerate(gen_clips):
            pred = _sample_generation(entry, process, clip["tokens"], 30_000 + i, device)
            generation.append({
                "model": model_name,
                "clip_id": clip["clip_id"],
                "piece_id": clip["piece_id"],
                "tokens": pred,
                "template_tokens": clip["tokens"],
                "sample_seed": 30_000 + i,
                "checkpoint_sha256": entry["checkpoint_sha256"],
            })
    for clip in gen_clips:
        generation.append({
            "model": "real",
            "clip_id": clip["clip_id"],
            "piece_id": clip["piece_id"],
            "tokens": clip["tokens"],
            "template_tokens": clip["tokens"],
            "sample_seed": None,
            "checkpoint_sha256": None,
        })

    gen_rows = []
    for g in generation:
        dist = interval_distribution(g["tokens"], pitch_min)
        onsets = [i for i in onset_positions(g["tokens"])]
        pitches = [pitch_min + g["tokens"][i] - 2 for i in onsets]
        gen_rows.append({
            "model": g["model"],
            "clip_id": g["clip_id"],
            "n_onsets": len(onsets),
            "turns": len(turn_positions(g["tokens"], pitch_min)),
            "pitch_range": (max(pitches) - min(pitches)) if pitches else 0,
            "mean_abs_interval": (
                mean(abs(int(k)) for k in dist.elements()) if dist else 0.0),
            "distinct_pitches": len(set(pitches)),
        })

    gates = acceptance_gates(models, processes, train_clips, summaries, pitch_min,
                             test_clips=test_clips, light_level=light_t, device=device)

    # --- 落盘
    write_csv(out / "records.csv", records)
    write_json(out / "summary.json", summaries)
    write_csv(out / "summary_by_condition.csv", summaries)
    write_csv(out / "generation.csv", gen_rows)
    write_json(out / "gates.json", gates)
    write_json(out / "damage_table.json",
               {mech: {str(t): v for t, v in rows.items()} for mech, rows in damage.items()})
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "metric_version": METRIC_VERSION,
        "profile": profile,
        "device": device,
        "elapsed_sec": round(time.time() - started, 1),
        "config": cfg,
        "profile_resolved": prof,
        "levels_reference": levels,
        "levels_local_calibrated": dict(zip(levels, local_levels)),
        "baseline_window": window_table,
        "dataset_sha256": spec.get("dataset_sha256"),
        "vocabulary_sha256": spec.get("vocabulary_sha256"),
        "checkpoints": {k: {kk: vv for kk, vv in v.items() if kk != "model"}
                        for k, v in models.items()},
        "n_records": len(records),
        "paired_input_groups": pairing_groups,
        "torch_version": torch.__version__,
        "python": __import__("sys").version.split()[0],
    }
    write_json(out / "manifest.json", manifest)

    figures = []
    try:
        figures = make_figures(out, summaries, damage, gen_rows, calibration, levels)
    except Exception as exc:  # 画图失败不应吞掉已有结果
        write_json(out / "figures_error.json", {"error": f"{type(exc).__name__}: {exc}"})
        if verbose:
            print(f"  画图失败：{exc}")

    if verbose:
        print(f"\n结果目录 {out}")
        print(f"记录 {len(records)} 条，用时 {manifest['elapsed_sec']}s")
        print(f"门槛：{'全部通过' if gates['all_passed'] else '未通过'}")
        for k in ("t0_copy_accuracy", "beats_keep_baseline_at_lightest",
                  "recovers_better_at_light_than_heavy"):
            print(f"  {k}: {'PASS' if gates[k]['passed'] else 'FAIL'}")
        if figures:
            print(f"图：{len(figures)} 张")
    return {"out_dir": str(out), "records": len(records), "gates": gates,
            "figures": figures, "summaries": summaries}


def write_acceptance(saved_dir, config_path, out_path="handoffs/D/acceptance.json"):
    """把结果目录整理成 D 的机器可读验收文件。"""
    out = Path(saved_dir)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    summaries = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    gates = json.loads((out / "gates.json").read_text(encoding="utf-8"))

    def pick(condition, model, mech, level):
        for r in summaries:
            if (r["condition"], r["model"], r["input_mechanism"], r["level_t"]) == (
                    condition, model, mech, level):
                return {
                    "pitch_accuracy": r["pitch_accuracy"],
                    "pitch_accuracy_piece_min": r["pitch_accuracy_piece_min"],
                    "pitch_accuracy_piece_max": r["pitch_accuracy_piece_max"],
                    "direction_accuracy": r["direction_accuracy"],
                    "turn_f1": r["turn_f1"],
                    "grouped_0_2": r["grouped_0_2"],
                    "grouped_3_5": r["grouped_3_5"],
                    "grouped_6plus": r["grouped_6plus"],
                    "grouped_6plus_total": r.get("grouped_6plus_total"),
                    "n_clips": r["n_clips"],
                    "n_pieces": r["n_pieces"],
                }
        return None

    levels = sorted({r["level_t"] for r in summaries})
    matched = {}
    for model in ("uniform", "local"):
        matched[model] = {
            str(t): pick("matched", model, model, t) for t in levels}
    baselines = {
        "keep": {str(t): pick("baseline", "baseline_keep", "uniform", t) for t in levels},
        "smooth": {str(t): pick("baseline", "baseline_smooth", "uniform", t) for t in levels},
    }
    cross = {}
    for model in ("uniform", "local"):
        for mech in ("uniform", "local"):
            if model == mech:
                continue
            cross[f"{model}_on_{mech}"] = {
                str(t): pick("cross", model, mech, t) for t in levels}

    report = {
        "schema_version": "1.0",
        "role": "D",
        "status": "ready_for_review",
        "verdict": ("gates_passed" if gates.get("all_passed") else
                    "blocked_model_does_not_meet_gates"),
        "metric_version": manifest["metric_version"],
        "profile": manifest["profile"],
        "generated_from": str(out),
        "data": {
            "dataset_sha256": manifest.get("dataset_sha256"),
            "vocabulary_sha256": manifest.get("vocabulary_sha256"),
            "data_status": "draft_not_frozen",
        },
        "checkpoints": manifest.get("checkpoints"),
        "levels_reference": manifest.get("levels_reference"),
        "levels_local_calibrated": manifest.get("levels_local_calibrated"),
        "baseline_window": manifest.get("baseline_window"),
        "gates": gates,
        "matched": matched,
        "cross": cross,
        "baselines": baselines,
        "counts": {
            "records": manifest.get("n_records"),
            "paired_input_groups": manifest.get("paired_input_groups"),
            "elapsed_sec": manifest.get("elapsed_sec"),
        },
        "artifacts": {
            "summary": str(out / "summary_by_condition.csv"),
            "records": str(out / "records.csv"),
            "gates": str(out / "gates.json"),
            "calibration": str(out / "cross_calibration.json"),
            "figures": str(out / "figures"),
        },
        "note": ("在当前两个模型上，全部三条实质门槛未通过；本文件记录的是"
                 "“模型不可用”的证据，不代表重建能力结论。"),
    }
    write_json(Path(out_path), report)
    return report


def recompute_gates(saved_dir, config_path, device="cpu"):
    """从已保存的汇总结果重算门槛（含需要重新采样的输入敏感性检查）。"""
    from melody_diffusion.processes.bundle import load_pair

    cfg = load_config(config_path)
    data, _ = load_clips(cfg)
    procs = load_pair(cfg["process_root"])
    processes = {name: procs[name][0] for name in procs}
    models = _load_models(cfg, device)
    pitch_min = int(json.loads(Path(cfg["vocabulary_path"]).read_bytes())["pitch_min"])
    summaries = json.loads((Path(saved_dir) / "summary.json").read_text(encoding="utf-8"))
    train_clips = data["train"][: cfg.get("gate_train_clips", 40)]
    levels = sorted({r["level_t"] for r in summaries if r["level_t"] > 0})
    gates = acceptance_gates(models, processes, train_clips, summaries, pitch_min,
                             test_clips=data["test"][:3], light_level=levels[0], device=device)
    write_json(Path(saved_dir) / "gates.json", gates)
    return gates


_NUMERIC_FIELDS = (
    "pitch_accuracy", "pitch_correct", "pitch_total", "direction_accuracy",
    "turn_f1", "turn_tp", "turn_fp", "turn_fn",
    "grouped_0_2", "grouped_3_5", "grouped_6plus", "grouped_6plus_total",
    "level_t", "reverse_t", "input_t", "forward_seed", "sample_seed",
    "damage_changed_fraction", "damage_mean_abs_shift", "damage_direction",
)


def _cast_record(row):
    out = dict(row)
    for field in _NUMERIC_FIELDS:
        if field in out:
            value = out[field]
            if value in ("", "None", None):
                out[field] = None
            elif field in ("level_t", "reverse_t", "input_t", "forward_seed",
                           "sample_seed", "grouped_6plus_total"):
                out[field] = int(float(value))
            else:
                out[field] = float(value)
    return out


def rebuild_baselines(saved_dir, config_path):
    """只重算两条基线（不重跑模型采样），用于改了选窗口径之后。

    模型记录原样保留，基线全部按新窗口重算后再汇总。
    """
    from melody_diffusion.processes.bundle import load_pair

    cfg = load_config(config_path)
    out = Path(saved_dir)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    prof = manifest["profile_resolved"]
    data, _ = load_clips(cfg)
    procs = load_pair(cfg["process_root"])
    processes = {name: procs[name][0] for name in procs}
    pitch_min = int(json.loads(Path(cfg["vocabulary_path"]).read_bytes())["pitch_min"])
    levels = [int(x) for x in manifest["levels_reference"]]
    calibrated = {int(k): v for k, v in manifest["levels_local_calibrated"].items()}
    local_levels = [calibrated[t] for t in levels]
    test_clips = data["test"][: prof["n_test_clips"]]
    val_clips = data["validation"]

    window_table = compute_window_table(cfg, processes, levels, local_levels,
                                        val_clips, pitch_min)
    write_json(out / "baseline_window.json", {
        "selected_on": "validation",
        "grid": cfg["baseline_window_grid"],
        "per_mechanism_level": window_table,
        "note": "键为 机制|参考档位；每个档位单独选窗口。",
    })

    new_rows = []
    for input_mech, process in processes.items():
        mech_levels = levels if input_mech == "uniform" else local_levels
        for t_ref, t_use in zip(levels, mech_levels):
            w = window_table[f"{input_mech}|{t_ref}"]["window"]
            for fseed in prof["forward_seeds"]:
                for clip in test_clips:
                    noisy = corrupt_tokens(process, clip["tokens"], t_use,
                                           10_000 + 17 * fseed + stable_seed(clip["clip_id"]) % 997)
                    stats = design.damage_stats(clip["tokens"], noisy, pitch_min)
                    for name, pred in (
                        ("baseline_keep", keep_input(noisy)),
                        ("baseline_smooth", median_smooth(noisy, w, pitch_min)),
                    ):
                        new_rows.append(baseline_record(
                            clip, noisy, stats, name, pred, input_mech, t_ref,
                            fseed, pitch_min))

    with (out / "records.csv").open(encoding="utf-8", newline="") as f:
        old = [_cast_record(r) for r in csv.DictReader(f)]
    kept = [r for r in old if r.get("condition") != "baseline"]
    write_csv(out / "records.csv", kept + new_rows)
    summaries = summarise(kept + new_rows)
    write_json(out / "summary.json", summaries)
    write_csv(out / "summary_by_condition.csv", summaries)
    return {"baseline_rows": len(new_rows), "model_rows": len(kept),
            "records": len(kept) + len(new_rows), "cells": len(summaries)}


def resummarise(saved_dir, config_path=None):
    """不重跑采样，从 records.csv 重新汇总（改了汇总口径时用）。"""
    out = Path(saved_dir)
    with (out / "records.csv").open(encoding="utf-8", newline="") as f:
        records = [_cast_record(r) for r in csv.DictReader(f)]
    verify_baseline_pairing(records)
    summaries = summarise(records)
    write_json(out / "summary.json", summaries)
    write_csv(out / "summary_by_condition.csv", summaries)
    return {"records": len(records), "cells": len(summaries)}


def render(saved_dir):
    """只重画图，不重跑采样：从已保存的 summary/damage/generation 结果重建图。

    改了画图逻辑或字体后用它，避免重复消耗算力。
    """
    from melody_diffusion.experiments.report import make_figures

    out = Path(saved_dir)
    summaries = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    damage = {
        mech: {int(t): v for t, v in rows.items()}
        for mech, rows in json.loads(
            (out / "damage_table.json").read_text(encoding="utf-8")).items()
    }
    gen_path = out / "generation.csv"
    gen_rows = []
    if gen_path.exists() and gen_path.stat().st_size:
        with gen_path.open(encoding="utf-8", newline="") as f:
            gen_rows = list(csv.DictReader(f))
        for row in gen_rows:
            row["mean_abs_interval"] = float(row["mean_abs_interval"])
    calibration = json.loads((out / "cross_calibration.json").read_text(encoding="utf-8"))
    levels = sorted({r["level_t"] for r in summaries})
    return make_figures(out, summaries, damage, gen_rows, calibration, levels)


if __name__ == "__main__":
    from argparse import ArgumentParser

    p = ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/experiments.yaml")
    p.add_argument("--profile", default="smoke", choices=["smoke", "full"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--figures-only", default=None,
                   help="只重画图，参数是已有的结果目录")
    p.add_argument("--recheck-gates", default=None,
                   help="只重算门槛（含输入敏感性采样），参数是已有的结果目录")
    p.add_argument("--write-acceptance", default=None,
                   help="整理 handoffs/D/acceptance.json，参数是已有的结果目录")
    p.add_argument("--resummarise", default=None,
                   help="只按 records.csv 重新汇总，不重跑采样")
    p.add_argument("--rebuild-baselines", default=None,
                   help="只重算两条基线，再汇总")
    a = p.parse_args()
    if a.figures_only:
        print(json.dumps(render(a.figures_only), ensure_ascii=False))
    elif a.recheck_gates:
        print(json.dumps(recompute_gates(a.recheck_gates, a.config), ensure_ascii=False))
    elif a.write_acceptance:
        write_acceptance(a.write_acceptance, a.config)
    elif a.resummarise:
        print(json.dumps(resummarise(a.resummarise), ensure_ascii=False))
    elif a.rebuild_baselines:
        print(json.dumps(rebuild_baselines(a.rebuild_baselines, a.config), ensure_ascii=False))
    else:
        run(a.config, profile=a.profile, device=a.device, out_dir=a.out_dir)
