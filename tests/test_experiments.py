"""D 角色实验骨架的人工样例：基线、损坏统计、档位校准、汇总口径。

这些用例的音高、音程、平均值都是手算的，改实现必须先改这里的期望值。
"""
import pytest

from melody_diffusion.experiments.baselines import keep_input, median_smooth, select_window
from melody_diffusion.experiments.design import (
    calibrate_cross_mapping,
    damage_stats,
    matched_matrix,
)
from melody_diffusion.experiments.runner import score_prediction, stable_seed, summarise
from melody_diffusion.metrics import pitch_accuracy

PITCH_MIN = 48


def clip(events):
    """events = [(起音格, 持续格数, MIDI), ...] -> 64 格 token。"""
    tokens = [0] * 64
    cursor = 0
    for pos, dur, midi in events:
        assert pos >= cursor
        tokens[pos] = 2 + midi - PITCH_MIN
        for k in range(pos + 1, pos + dur):
            tokens[k] = 1
        cursor = pos + dur
    return tokens


STAIRS = [(0, 4, 60), (4, 4, 64), (8, 4, 62), (12, 4, 65)]


# ------------------------------------------------------------------ 基线

def test_keep_input_returns_a_copy():
    src = clip(STAIRS)
    out = keep_input(src)
    assert out == src and out is not src
    out[0] = 0
    assert src[0] != 0


def test_median_smooth_zero_window_is_identity():
    src = clip(STAIRS)
    assert median_smooth(src, 0) == src


def test_median_smooth_removes_outlier():
    # 60, 60, 72, 60, 60：第三个音是离群值
    toks = clip([(0, 4, 60), (4, 4, 60), (8, 4, 72), (12, 4, 60), (16, 4, 60)])
    out = median_smooth(toks, 1)
    assert out[8] == 2 + 60 - PITCH_MIN
    # 五个音都在窗口内被中位数修回 60
    assert [out[i] for i in (0, 4, 8, 12, 16)] == [2 + 60 - PITCH_MIN] * 5


def test_median_smooth_truncates_window_at_boundary():
    # 段尾只有两个样本时取二者中位数（66），这是截断窗口的已知代价，记录在此防止被无意改掉
    toks = clip([(0, 4, 60), (4, 4, 60), (8, 4, 72), (12, 4, 60)])
    out = median_smooth(toks, 1)
    assert out[12] == 2 + 66 - PITCH_MIN


def test_median_smooth_does_not_cross_rest():
    # 起音在 0 和 8，中间是休止：两段互不借用
    toks = clip([(0, 4, 60), (8, 4, 72)])
    out = median_smooth(toks, 2)
    assert out[0] == 2 + 60 - PITCH_MIN
    assert out[8] == 2 + 72 - PITCH_MIN


def test_select_window_prefers_smaller_on_tie():
    gt = clip(STAIRS)
    picked = select_window(
        [gt], [gt], [0, 1, 2],
        lambda pred, gold: pitch_accuracy(gold, pred, PITCH_MIN)["rate"] or 0.0,
    )
    assert picked["window"] == 0 and picked["validation_score"] == 1.0


def test_select_window_picks_repaired_window():
    gt = clip([(0, 4, 60), (4, 4, 60), (8, 4, 60), (12, 4, 60), (16, 4, 60)])
    corrupted = clip([(0, 4, 60), (4, 4, 60), (8, 4, 72), (12, 4, 60), (16, 4, 60)])
    picked = select_window(
        [gt], [corrupted], [0, 1],
        lambda pred, gold: pitch_accuracy(gold, pred, PITCH_MIN)["rate"],
    )
    assert picked["window"] == 1


# ------------------------------------------------------------------ 损坏统计

def test_damage_stats_small_shift_keeps_direction():
    gt = clip(STAIRS)  # +4, -2, +3
    noisy = clip([(0, 4, 61), (4, 4, 65), (8, 4, 63), (12, 4, 66)])
    s = damage_stats(gt, noisy, PITCH_MIN)
    assert s["changed_fraction"] == 1.0
    assert s["mean_abs_shift"] == 1.0
    assert s["direction_damage"] == 0.0


def test_damage_stats_reversed_contour_breaks_every_direction():
    gt = clip(STAIRS)  # +4, -2, +3
    noisy = clip([(0, 4, 65), (4, 4, 62), (8, 4, 64), (12, 4, 60)])  # -3, +2, -4
    s = damage_stats(gt, noisy, PITCH_MIN)
    assert s["changed_fraction"] == 1.0
    assert s["mean_abs_shift"] == pytest.approx(3.5)
    assert s["direction_damage"] == 1.0


def test_damage_stats_identity_is_zero():
    gt = clip(STAIRS)
    s = damage_stats(gt, gt, PITCH_MIN)
    assert s["changed_fraction"] == 0.0
    assert s["mean_abs_shift"] == 0.0
    assert s["direction_damage"] == 0.0


# ------------------------------------------------------------------ 档位校准

def _stats(changed):
    return {"changed_fraction": changed, "mean_abs_shift": 1.0, "direction_damage": 0.5}


def test_calibration_matches_by_damage_fraction():
    uniform = {0: _stats(0.0), 10: _stats(0.5), 20: _stats(0.9)}
    local = {0: _stats(0.0), 5: _stats(0.2), 15: _stats(0.55), 40: _stats(0.92)}
    out = calibrate_cross_mapping({"uniform": uniform, "local": local}, [0, 10, 20])
    assert out["mapping"] == {"0": 0, "10": 15, "20": 40}
    for row in out["per_level"]:
        # 残差必须报告三项，即使只用改动比例做匹配
        assert set(row["residual"]) == {"changed_fraction", "mean_abs_shift", "direction_damage"}


def test_calibration_rejects_unknown_reference_level():
    with pytest.raises(ValueError):
        calibrate_cross_mapping(
            {"uniform": {0: _stats(0.0)}, "local": {0: _stats(0.0)}}, [99])


def test_matched_matrix_four_cells():
    cells = matched_matrix()
    assert len(cells) == 4
    assert sum(1 for _, _, m in cells if m) == 2


# ------------------------------------------------------------------ 汇总口径

def _row(clip_id, piece_id, acc, level=10, condition="matched", model="uniform", mech="uniform"):
    return {
        "condition": condition, "model": model, "input_mechanism": mech,
        "level_t": level, "clip_id": clip_id, "piece_id": piece_id,
        "pitch_accuracy": acc, "direction_accuracy": acc, "turn_f1": acc,
        "grouped_0_2": acc, "grouped_3_5": acc, "grouped_6plus": acc,
        "damage_changed_fraction": 0.5, "damage_mean_abs_shift": 2.0,
    }


def test_summarise_averages_within_clip_then_piece():
    rows = [
        _row("c1", "p1", 0.2), _row("c1", "p1", 0.4),   # 同片段两次采样 -> 0.3
        _row("c2", "p1", 0.6),                           # 同作品第二个片段
        _row("c3", "p2", 0.9),                           # 另一个作品
    ]
    out = summarise(rows)
    assert len(out) == 1
    cell = out[0]
    # 作品 p1 = (0.3 + 0.6)/2 = 0.45；作品 p2 = 0.9；总体 = 0.675
    assert cell["pitch_accuracy"] == pytest.approx(0.675)
    assert cell["pitch_accuracy_piece_min"] == pytest.approx(0.45)
    assert cell["pitch_accuracy_piece_max"] == pytest.approx(0.9)
    assert cell["n_clips"] == 3 and cell["n_pieces"] == 2 and cell["n_records"] == 4


def test_summarise_skips_none_values():
    rows = [_row("c1", "p1", 0.4), _row("c2", "p1", None)]
    out = summarise(rows)
    assert out[0]["pitch_accuracy"] == 0.4


# ------------------------------------------------------------------ 其他

def test_stable_seed_is_reproducible_and_distinct():
    assert stable_seed("a", 1) == stable_seed("a", 1)
    assert stable_seed("a", 1) != stable_seed("a", 2)


def test_score_prediction_reports_turn_f1():
    gt = clip(STAIRS)
    s = score_prediction(gt, gt, PITCH_MIN)
    assert s["pitch_accuracy"] == 1.0
    assert s["turn_f1"] == 1.0
    assert s["grouped_6plus"] is None  # 本片没有 6 半音以上的音程


def test_verify_baseline_pairing_rejects_mismatch():
    from melody_diffusion.experiments.runner import verify_baseline_pairing

    good = [
        {"input_mechanism": "uniform", "level_t": 10, "forward_seed": 0,
         "clip_id": "c1", "input_tokens": [1, 2, 3], "model": "uniform",
         "condition": "matched"},
        {"input_mechanism": "uniform", "level_t": 10, "forward_seed": 0,
         "clip_id": "c1", "input_tokens": [1, 2, 3], "model": "baseline_keep",
         "condition": "baseline"},
    ]
    assert verify_baseline_pairing(good) == 1

    bad = good + [dict(good[1], input_tokens=[1, 2, 4])]
    with pytest.raises(AssertionError):
        verify_baseline_pairing(bad)


# ------------------------------------------------------------------ 最近邻与案例

def test_dtw_similarity_identity_and_transposition():
    from melody_diffusion.experiments.similarity import dtw_similarity

    a = [60, 62, 64, 62]
    assert dtw_similarity(a, a) == 1.0
    # 整体移调 7 个半音，轮廓相同 -> 仍为 1.0
    assert dtw_similarity(a, [p + 7 for p in a]) == 1.0
    # 轮廓相反：|Δ| 均值 4 -> 1 - 4/12
    assert dtw_similarity([60, 62, 64], [60, 58, 56]) == pytest.approx(1 - 4 / 12)


def test_dtw_handles_empty_and_length_mismatch():
    from melody_diffusion.experiments.similarity import dtw_similarity

    assert dtw_similarity([], [60]) is None
    # 长度不同仍可对齐：单音与同音开头的旋律
    assert dtw_similarity([60], [60, 60, 60]) == 1.0


def test_shingle_overlap_and_duplicates():
    from melody_diffusion.experiments.similarity import (
        exact_duplicates, interval_seq, shingle_overlap)

    a = [60, 62, 64, 65, 67, 69]
    b = [55, 57, 59, 60, 62, 64]  # 同轮廓、移调
    assert shingle_overlap(interval_seq(a), interval_seq(b)) == 1.0
    assert shingle_overlap(interval_seq(a), interval_seq([60, 60, 60, 60, 60, 60])) == 0.0
    assert exact_duplicates(a, [("x", b), ("y", [60, 61, 62])]) == ["x"]


def test_case_leap_flattening():
    from melody_diffusion.experiments.cases import _leap_stats

    # 原曲 60->67 是 +7 的大跳，预测改成 60->62（+2）
    gt = clip([(0, 4, 60), (4, 4, 67)])
    pred = clip([(0, 4, 60), (4, 4, 62)])
    total, flat = _leap_stats(gt, pred, PITCH_MIN)
    assert total == 1 and flat == 1
    # 保留大跳则不算改平
    assert _leap_stats(gt, gt, PITCH_MIN) == (1, 0)
