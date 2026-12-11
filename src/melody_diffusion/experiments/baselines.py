"""D 角色的两条基线（任务书 C2）。

基线一：直接保留损坏输入，用来看模型有没有净改善。
基线二：对每个起音，用同段内邻近起音音高的中位数做局部平滑，节奏保持不变；
        平滑窗口只在验证集选，选完冻结，不碰测试集。

两条基线与模型处理完全相同的损坏输入，因此可以直接配对比较。
"""
from __future__ import annotations

from statistics import median

from melody_diffusion.metrics import onset_positions, pitch_map, segments

PITCH_MIN_DEFAULT = 48


def keep_input(tokens):
    """基线一：原样返回损坏输入。"""
    return list(tokens)


def median_smooth(tokens, window, pitch_min=PITCH_MIN_DEFAULT):
    """基线二：邻近起音音高取中位数，起音位置与休止/延音不动。

    只在同一段落内取邻音，跨休止不借用；窗口在段首段尾自动截断。
    window=0 等价于不做平滑，与基线一相同。
    """
    if window < 0:
        raise ValueError("window 不能为负")
    if window == 0:
        return list(tokens)
    pm = pitch_map(tokens, pitch_min)
    out = list(tokens)
    for seg in segments(tokens):
        pitches = [pm[i] for i in seg]
        for k, pos in enumerate(seg):
            lo = max(0, k - window)
            hi = min(len(seg), k + window + 1)
            value = int(round(median(pitches[lo:hi])))
            value = max(pitch_min, min(pitch_min + 36, value)) if pitch_min == 48 else value
            out[pos] = 2 + value - pitch_min
    return out


def select_window(gt_list, corrupted_list, grid, metric_fn, pitch_min=PITCH_MIN_DEFAULT):
    """只在验证集上选平滑窗口。

    grid 为候选半窗，metric_fn(pred_tokens, gt_tokens) 返回越大越好的分数
    （用 metrics.pitch_accuracy 时取 rate）。分数相同取更小的窗口，避免无谓改动。
    """
    if len(gt_list) != len(corrupted_list):
        raise ValueError("输入长度不一致")
    if not gt_list:
        raise ValueError("验证集为空")
    best = None
    for w in sorted(grid):
        total = 0.0
        for gt, corrupted in zip(gt_list, corrupted_list):
            pred = median_smooth(corrupted, w, pitch_min)
            total += metric_fn(pred, gt)
        score = total / len(gt_list)
        if best is None or score > best[1] + 1e-12:
            best = (w, score)
    return {"window": best[0], "validation_score": best[1]}
