"""生成结果与训练旋律的最近邻相似度（任务书 C3 的记忆讨论）。

做法：
- 把每个片段的起音音高串按时间顺序取出，做移调不变处理（减去首音）；
- 用 DTW 计算两条旋律的最小对齐代价，折算成 0–1 的相似度；
- 另算 5 音程片段的包含度，作为第二种独立判据。

参照系：真实测试片段来自不同作品（数据按作品分组拆分），它们与训练集的最大相似度
就是“互不相关的旋律也会有多像”的基线。生成结果若明显高于这条基线，才值得讨论记忆。
"""
from __future__ import annotations

from melody_diffusion.metrics import onset_positions

K_SHINGLE = 5
MAX_STEP_COST = 12.0


def onset_pitches(tokens, pitch_min=48):
    """按时间顺序取出所有起音音高。"""
    return [pitch_min + tokens[i] - 2 for i in onset_positions(tokens)]


def interval_seq(pitches):
    return [b - a for a, b in zip(pitches, pitches[1:])]


def _normalise(pitches):
    """移调不变：以首音归零。"""
    if not pitches:
        return []
    root = pitches[0]
    return [p - root for p in pitches]


def dtw_similarity(a, b):
    """两条音高串的对齐相似度，1 为完全一致，0 为平均每步差 12 半音以上。

    若任一条为空返回 None（不参与统计）。
    """
    a, b = _normalise(a), _normalise(b)
    if not a or not b:
        return None
    n, m = len(a), len(b)
    prev = [0.0] + [float("inf")] * m
    for i in range(1, n + 1):
        cur = [float("inf")] * (m + 1)
        for j in range(1, m + 1):
            cost = abs(a[i - 1] - b[j - 1])
            cur[j] = cost + min(prev[j], cur[j - 1], prev[j - 1])
        prev = cur
    # 用较长一方的长度归一化（DTW 路径长度介于 max(n,m) 与 n+m 之间，
    # 取 max 是更保守的估计，避免短旋律把相似度顶满）
    mean_step = prev[m] / max(n, m)
    return max(0.0, min(1.0, 1.0 - mean_step / MAX_STEP_COST))


def _shingles(seq, k=K_SHINGLE):
    if len(seq) < k:
        return set()
    return {tuple(seq[i:i + k]) for i in range(len(seq) - k + 1)}


def shingle_overlap(a, b, k=K_SHINGLE):
    """音程 n-gram 的包含度：共有片段数 / 较短一方的片段数。"""
    sa, sb = _shingles(a, k), _shingles(b, k)
    if not sa or not sb:
        return None
    return len(sa & sb) / min(len(sa), len(sb))


def transposition_normalised(pitches):
    """移调不变的音高序列，用于查“换调后的完全重复”。"""
    return tuple(_normalise(pitches))


def nearest_neighbour(pitches, candidates, pitch_min=48):
    """在候选里找最相似的一条，返回 (最佳谁, DTW 相似度, n-gram 包含度)。"""
    best = None
    for name, cand in candidates:
        sim = dtw_similarity(pitches, cand)
        if sim is None:
            continue
        if best is None or sim > best[1]:
            best = (name, sim, shingle_overlap(interval_seq(pitches),
                                               interval_seq(cand)))
    return best


def exact_duplicates(pitches, candidates):
    """移调后完全相同的训练片段列表（真正的逐音重复）。"""
    target = transposition_normalised(pitches)
    return [name for name, cand in candidates
            if transposition_normalised(cand) == target]


def summarise(values):
    """给一组相似度算均值、中位数、最大与分位数。"""
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return {"n": 0}
    n = len(vals)

    def q(p):
        return vals[min(n - 1, int(p * n))]

    return {
        "n": n,
        "mean": sum(vals) / n,
        "median": q(0.5),
        "p90": q(0.9),
        "max": vals[-1],
    }
