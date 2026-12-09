"""A3 指标（D 角色草案）：音高准确率、方向一致率、转折点F1、分组恢复率、音程分布。

## 统一约定（与任务书 A3 对齐，改动前必须走版本冻结）

- token 为 64 格：``0 = REST``、``1 = HOLD``、``>=2`` 为起音，音高 = ``2 + midi - pitch_min``。
- 重构实验中原曲与预测**共享起音位置**（``onset_mask``）。所有指标只在原曲起音位置上定义；
  预测在该位置给出 REST/HOLD 一律记为“未恢复”，不静默跳过。
- **跨休止不连接音程**：一对相邻起音必须落在同一段落（中间没有 REST）内，才计入音程类指标。
- 转折点：先忽略连续同音（把连续相同的音高折叠成一段，取该段第一个起音位置作为代表），
  再在代表序列上看方向；方向由上变下或下变上处记为该“共享音符”的位置。按位置精确匹配。
- 半音是相邻钢琴键的距离。阈值（0–2 / 3–5 / 6+）只是操作定义，本身不含好坏判断。
"""
from collections import Counter

REST = 0
HOLD = 1
ONSET = 2

# 分组恢复率的音程分组（绝对值，单位：半音）
INTERVAL_BUCKETS = ("0-2", "3-5", "6+")

DEFAULT_PITCH_MIN = 48


# ---------------------------------------------------------------- 基础结构

def onset_positions(tokens):
    """返回所有起音格的位置（升序）。"""
    return tuple(i for i, t in enumerate(tokens) if t >= ONSET)


def segments(tokens):
    """按 REST 切分成若干段落；每段是一串相邻起音的位置。

    跨休止不连接：不同段之间不产生音程。
    """
    out, run = [], []
    for i, t in enumerate(tokens):
        if t >= ONSET:
            run.append(i)
        elif t == REST:
            if run:
                out.append(tuple(run))
                run = []
    if run:
        out.append(tuple(run))
    return tuple(out)


def pitch_map(tokens, pitch_min=DEFAULT_PITCH_MIN):
    """起音位置 -> MIDI 音高。"""
    return {i: pitch_min + t - 2 for i, t in enumerate(tokens) if t >= ONSET}


def interval_pairs(gt_tokens, pitch_min=DEFAULT_PITCH_MIN):
    """原曲中所有可评估的相邻起音对：[(pos_a, pos_b, gt_interval), ...]。

    只在同一段落内配对，跨休止不计。
    """
    pm = pitch_map(gt_tokens, pitch_min)
    pairs = []
    for seg in segments(gt_tokens):
        for a, b in zip(seg, seg[1:]):
            pairs.append((a, b, pm[b] - pm[a]))
    return pairs


def _bucket(interval):
    m = abs(interval)
    if m <= 2:
        return "0-2"
    if m <= 5:
        return "3-5"
    return "6+"


# ---------------------------------------------------------------- 1. 音高准确率

def pitch_accuracy(gt_tokens, pred_tokens, pitch_min=DEFAULT_PITCH_MIN):
    """在原曲起音位置，预测音高与原曲一致的比例。

    分母 = 原曲起音数；预测位置为 REST/HOLD 也算错。
    """
    gm = pitch_map(gt_tokens, pitch_min)
    pm = pitch_map(pred_tokens, pitch_min)
    correct = sum(1 for i, p in gm.items() if pm.get(i) == p)
    return {"correct": correct, "total": len(gm), "rate": correct / len(gm) if gm else None}


# ---------------------------------------------------------------- 2. 方向一致率

def direction_accuracy(gt_tokens, pred_tokens, pitch_min=DEFAULT_PITCH_MIN):
    """相邻起音的音程符号是否一致（上行 / 同音 / 下行 三类）。

    同音（音程为 0）单独成类，与上行、下行同等对待。
    只要有一端缺音高，该对记为不一致。
    """
    gm = pitch_map(gt_tokens, pitch_min)
    pm = pitch_map(pred_tokens, pitch_min)
    # 三类固定都出现，方便结果表按列对齐（缺样本的类 total 为 0）
    per_class = {k: {"correct": 0, "total": 0} for k in ("上行", "同音", "下行")}
    correct = total = 0
    for a, b, gt_int in interval_pairs(gt_tokens, pitch_min):
        cls = "同音" if gt_int == 0 else ("上行" if gt_int > 0 else "下行")
        pa, pb = pm.get(a), pm.get(b)
        ok = pa is not None and pb is not None and _sign(pb - pa) == _sign(gt_int)
        per_class[cls]["total"] += 1
        total += 1
        if ok:
            per_class[cls]["correct"] += 1
            correct += 1
    return {
        "correct": correct,
        "total": total,
        "rate": correct / total if total else None,
        "per_class": {
            k: dict(v, rate=v["correct"] / v["total"] if v["total"] else None)
            for k, v in per_class.items()
        },
        # 只是为对谱方便，保留 gt/pred 的映射，不参与指标
        "_gt": gm,
        "_pred": pm,
    }


def _sign(x):
    return (x > 0) - (x < 0)


# ---------------------------------------------------------------- 3. 转折点 F1

def turn_positions(tokens, pitch_min=DEFAULT_PITCH_MIN):
    """转折点所在的音符位置集合。

    做法：在每段落内先忽略连续同音（折叠成一段，取首个起音位置），得到代表序列；
    在代表序列上算方向；方向由上变下 / 下变上处，记在两个方向共享的那个代表位置上。
    """
    pm = pitch_map(tokens, pitch_min)
    turns = set()
    for seg in segments(tokens):
        reps, prev = [], None
        for i in seg:
            if pm[i] != prev:  # 忽略连续同音
                reps.append(i)
                prev = pm[i]
        dirs = [_sign(pm[b] - pm[a]) for a, b in zip(reps, reps[1:])]
        for k in range(1, len(dirs)):
            if dirs[k] != dirs[k - 1]:
                turns.add(reps[k])  # 前一段与后一段共享的音符
    return frozenset(turns)


def turn_f1(gt_tokens, pred_tokens, pitch_min=DEFAULT_PITCH_MIN):
    """单片段转折点 F1：按音符位置精确匹配。

    ⚠ 不要单独用这个数下结论。在本数据集上实测：把每个起音随机换成别的音高，
    转折点 F1 仍有 **0.45**（因为随机序列几乎在每一步都转折，真值转折很容易被“撞中”）。
    必须与「保留损坏输入」和「中位数平滑」两条基线并列报告，否则会把噪声当成能力。
    """
    g = turn_positions(gt_tokens, pitch_min)
    p = turn_positions(pred_tokens, pitch_min)
    tp = len(g & p)
    return {"tp": tp, "fp": len(p - g), "fn": len(g - p), "gt_turns": len(g), "pred_turns": len(p)}


def has_evaluable_turn(tokens, pitch_min=DEFAULT_PITCH_MIN):
    """该片段在原曲中是否至少有一个可评估转折（否则应单列并报告数量）。"""
    return bool(turn_positions(tokens, pitch_min))


# ---------------------------------------------------------------- 4. 分组恢复率

def grouped_recovery(gt_tokens, pred_tokens, pitch_min=DEFAULT_PITCH_MIN):
    """按原曲音程大小分组，统计预测音程“恢复为原值”（完全相等）的比例。"""
    pm = pitch_map(pred_tokens, pitch_min)
    out = {b: {"restored": 0, "total": 0} for b in INTERVAL_BUCKETS}
    for a, b, gt_int in interval_pairs(gt_tokens, pitch_min):
        pa, pb = pm.get(a), pm.get(b)
        restored = pa is not None and pb is not None and (pb - pa) == gt_int
        bucket = _bucket(gt_int)
        out[bucket]["total"] += 1
        if restored:
            out[bucket]["restored"] += 1
    for v in out.values():
        v["rate"] = v["restored"] / v["total"] if v["total"] else None
    return out


# ---------------------------------------------------------------- 5. 音程分布

def interval_distribution(tokens, pitch_min=DEFAULT_PITCH_MIN):
    """相邻音高差的分布（带符号），跨休止不计。"""
    return Counter(gt_int for _, _, gt_int in interval_pairs(tokens, pitch_min))


# ---------------------------------------------------------------- 汇总

def evaluate(gt_tokens, pred_tokens, pitch_min=DEFAULT_PITCH_MIN):
    """一个片段的全部指标。"""
    return {
        "pitch_accuracy": pitch_accuracy(gt_tokens, pred_tokens, pitch_min),
        "direction": direction_accuracy(gt_tokens, pred_tokens, pitch_min),
        "turn": turn_f1(gt_tokens, pred_tokens, pitch_min),
        "grouped": grouped_recovery(gt_tokens, pred_tokens, pitch_min),
        "interval_dist": interval_distribution(pred_tokens, pitch_min),
    }


def aggregate(results):
    """把逐片段结果汇总成一张表。

    先在片段内汇总，再汇总到作品——调用方应按 piece_id 分组后再喂入，避免把同曲切片
    当成独立作品扩大样本量（C4）。
    """
    n = len(results)
    if not n:
        raise ValueError("no results")
    pa_c = sum(r["pitch_accuracy"]["correct"] for r in results)
    pa_t = sum(r["pitch_accuracy"]["total"] for r in results)
    d_c = sum(r["direction"]["correct"] for r in results)
    d_t = sum(r["direction"]["total"] for r in results)
    tp = sum(r["turn"]["tp"] for r in results)
    fp = sum(r["turn"]["fp"] for r in results)
    fn = sum(r["turn"]["fn"] for r in results)
    groups = {b: {"restored": 0, "total": 0} for b in INTERVAL_BUCKETS}
    for r in results:
        for b, v in r["grouped"].items():
            groups[b]["restored"] += v["restored"]
            groups[b]["total"] += v["total"]
    for v in groups.values():
        v["rate"] = v["restored"] / v["total"] if v["total"] else None
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else (
        0.0 if tp + fp + fn else None)
    return {
        "clips": n,
        "pitch_accuracy": {"correct": pa_c, "total": pa_t, "rate": pa_c / pa_t if pa_t else None},
        "direction": {"correct": d_c, "total": d_t, "rate": d_c / d_t if d_t else None},
        "turn": {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1,
            "clips_without_evaluable_turns": sum(
                1 for r in results if r["turn"]["gt_turns"] == 0),
        },
        "grouped": groups,
    }
