"""人工样例验收 A3 指标（D 角色）。

每个用例的音高、音程、转折点都是手算的，见注释。任何人改 metrics.py 都必须先让这些用例通过，
否则 D 的“指标人工样例正确”验收不成立。
"""
import pytest

from melody_diffusion.metrics import (aggregate, direction_accuracy, evaluate,
    grouped_recovery, interval_distribution, interval_pairs, pitch_accuracy,
    segments, turn_f1, turn_positions)

PITCH_MIN = 48


def clip(events):
    """events = [(起音格, 持续格数, MIDI), ...] -> 64 格 token。

    HOLD 填满时值内部，REST 由默认 0 补齐。位置越界或重叠直接报错。
    """
    tokens = [0] * 64
    cursor = 0
    for pos, dur, midi in events:
        assert pos >= cursor, "overlapping events"
        tokens[pos] = 2 + midi - PITCH_MIN
        for k in range(pos + 1, pos + dur):
            tokens[k] = 1
        cursor = pos + dur
    return tokens


# 上行、下行、上行：+4 / -2 / +3 -> 方向 (+, -, +) -> 转折点在 4 和 8（两个）
STAIRS = [(0, 4, 60), (4, 4, 64), (8, 4, 62), (12, 4, 65)]
# 单调上行 +2 / +2 / +1 -> 无转折
UP = [(0, 4, 60), (4, 4, 62), (8, 4, 64), (12, 4, 65)]
# 连续同音：60,60,64,64,62 -> 忽略连续同音后 (+, -)，转折点在 8
REPEAT = [(0, 4, 60), (4, 4, 60), (8, 4, 64), (12, 4, 64), (16, 4, 62)]


def test_segments_split_at_rest():
    t = clip([(0, 4, 60), (6, 4, 64)])  # 起音在 0 和 6，4、5 是 REST
    assert segments(t) == ((0,), (6,))
    # 跨休止不连接音程：两段各只有一个音 -> 没有可评估音程
    assert interval_pairs(t) == []


def test_interval_pairs_skip_rests():
    t = clip(STAIRS)
    assert interval_pairs(t) == [(0, 4, 4), (4, 8, -2), (8, 12, 3)]


def test_pitch_accuracy_exact_and_partial():
    gt = clip(STAIRS)
    assert pitch_accuracy(gt, gt) == {"correct": 4, "total": 4, "rate": 1.0}
    # 第三个音改错：3/4
    pred = clip([(0, 4, 60), (4, 4, 64), (8, 4, 63), (12, 4, 65)])
    assert pitch_accuracy(gt, pred) == {"correct": 3, "total": 4, "rate": 0.75}


def test_prediction_missing_onset_counts_as_wrong_not_skipped():
    gt = clip(STAIRS)
    # 起音 8 位置给了 REST：必须记为错，且分母仍是 4
    pred = [0] * 64
    for pos, dur, midi in [(0, 4, 60), (4, 4, 64), (12, 4, 65)]:
        pred[pos] = 2 + midi - PITCH_MIN
    r = pitch_accuracy(gt, pred)
    assert r["total"] == 4 and r["correct"] == 3


def test_direction_accuracy_all_wrong_and_class_counting():
    gt = clip(STAIRS)  # +4, -2, +3 -> 上行、下行、上行
    pred = clip([(0, 4, 60), (4, 4, 60), (8, 4, 66), (12, 4, 65)])  # 0, +6, -1
    r = direction_accuracy(gt, pred)
    # 第 1 对 上行 vs 同音 -> 错；第 2 对 下行 vs 上行 -> 错；第 3 对 上行 vs 下行 -> 错
    assert r["correct"] == 0 and r["total"] == 3
    assert r["rate"] == 0.0
    assert r["per_class"]["上行"]["total"] == 2
    assert r["per_class"]["下行"]["total"] == 1
    assert r["per_class"]["同音"]["total"] == 0


def test_direction_accuracy_counts_same_pitch_as_its_own_class():
    gt = clip([(0, 4, 60), (4, 4, 60), (8, 4, 62)])  # 0, +2
    pred = clip([(0, 4, 60), (4, 4, 61), (8, 4, 63)])  # +1, +2
    r = direction_accuracy(gt, pred)
    # 真值第 1 对是同音，预测是上行 -> 错；第 2 对都是上行 -> 对
    assert r["correct"] == 1 and r["total"] == 2
    assert r["per_class"]["同音"] == {"correct": 0, "total": 1, "rate": 0.0}
    assert r["per_class"]["上行"] == {"correct": 1, "total": 1, "rate": 1.0}


def test_turn_positions_hand_computed():
    assert turn_positions(clip(STAIRS)) == frozenset({4, 8})
    assert turn_positions(clip(UP)) == frozenset()
    # 连续同音被忽略：60,60,64,64,62 -> 唯一的转折在位置 8
    assert turn_positions(clip(REPEAT)) == frozenset({8})


def test_turn_f1_perfect_and_flattened():
    gt = clip(STAIRS)
    assert turn_f1(gt, gt) == {"tp": 2, "fp": 0, "fn": 0, "gt_turns": 2, "pred_turns": 2}
    # 把台阶“改平”：预测单调上行，真值两个转折全部漏检
    pred = clip([(0, 4, 60), (4, 4, 62), (8, 4, 64), (12, 4, 66)])
    r = turn_f1(gt, pred)
    assert r == {"tp": 0, "fp": 0, "fn": 2, "gt_turns": 2, "pred_turns": 0}


def test_grouped_recovery_buckets():
    gt = clip(STAIRS)  # +4(3-5), -2(0-2), +3(3-5)
    pred = clip([(0, 4, 60), (4, 4, 64), (8, 4, 62), (12, 4, 64)])  # +4, -2, +2
    g = grouped_recovery(gt, pred)
    assert g["3-5"] == {"restored": 1, "total": 2, "rate": 0.5}
    assert g["0-2"] == {"restored": 1, "total": 1, "rate": 1.0}
    assert g["6+"] == {"restored": 0, "total": 0, "rate": None}


def test_interval_distribution_signed():
    assert interval_distribution(clip(STAIRS)) == {4: 1, -2: 1, 3: 1}


def test_aggregate_micro_average_and_empty_turn_clips():
    gt = clip(STAIRS)
    up = clip(UP)
    pred_up_shifted = clip([(0, 4, 62), (4, 4, 64), (8, 4, 65), (12, 4, 67)])
    a = evaluate(gt, gt)
    b = evaluate(up, pred_up_shifted)
    s = aggregate([a, b])
    # 音高：4+4 个起音，第一个片段全对，第二个全错 -> 0.5
    assert s["pitch_accuracy"] == {"correct": 4, "total": 8, "rate": 0.5}
    # 转折：STAIRS 有 2 个真值转折且全中；UP 无真值转折 -> 单列计数 1
    assert s["turn"]["tp"] == 2 and s["turn"]["fn"] == 0
    assert s["turn"]["clips_without_evaluable_turns"] == 1
    assert s["clips"] == 2


def test_aggregate_rejects_empty():
    with pytest.raises(ValueError):
        aggregate([])
