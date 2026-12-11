"""D 角色的实验设计：噪声档位、损坏统计、跨机制档位校准。

任务书 C1 的要求：
- 每种机制选 6 个覆盖轻到重的噪声等级，并加入不加噪的检查点；
- 匹配测试按真实时间步重建；
- 跨机制测试没有天然正确的时间步，只能在验证集依据损坏比例、平均偏移等
  预定规则校准，并冻结映射，不用测试结果挑时间步。

本模块只做“设计”这一层，不碰模型，因此可以脱离 PyTorch 单独测试。
"""
from __future__ import annotations

import math
from statistics import mean

from melody_diffusion.metrics import interval_pairs, pitch_map

PITCH_MIN_DEFAULT = 48

# 损坏统计用的三项：实际改动比例、平均音高偏移、方向损坏率
STAT_KEYS = ("changed_fraction", "mean_abs_shift", "direction_damage")


def _sign(x):
    return (x > 0) - (x < 0)


def damage_stats(gt_tokens, noisy_tokens, pitch_min=PITCH_MIN_DEFAULT):
    """一段旋律在加噪后的损坏统计。

    changed_fraction：原曲起音里音高被改动的比例（改回原音不算改动，按当前结果计）。
    mean_abs_shift：被改动音符的平均绝对音高偏移（半音），没有改动时为 0。
    direction_damage：原曲相邻起音对的走向被改变的比例，跨休止的不参与。
    """
    gt = pitch_map(gt_tokens, pitch_min)
    nz = pitch_map(noisy_tokens, pitch_min)
    changed = [abs(nz[i] - gt[i]) for i in gt if nz.get(i) != gt[i]]
    pairs = interval_pairs(gt_tokens, pitch_min)
    broken = sum(
        1
        for a, b, d in pairs
        if a in nz and b in nz and _sign(nz[b] - nz[a]) != _sign(d)
    )
    return {
        "changed_fraction": len(changed) / len(gt) if gt else 0.0,
        "mean_abs_shift": mean(changed) if changed else 0.0,
        "direction_damage": broken / len(pairs) if pairs else 0.0,
        "n_onsets": len(gt),
        "n_pairs": len(pairs),
    }


def level_grid(process, max_levels=None):
    """进程所有时间步，0 到 T。"""
    t_max = int(process.Q.shape[0] - 1)
    grid = list(range(0, t_max + 1))
    if max_levels is not None:
        grid = grid[: max_levels + 1]
    return grid


def calibrate_cross_mapping(stats_by_mechanism, reference_levels, stat_keys=STAT_KEYS,
                            match_keys=("changed_fraction",)):
    """在验证集上把两种机制的噪声档位配对，返回冻结映射。

    只按 match_keys 做匹配（默认“实际改动比例”）。原因是两种机制的物理差别本来就
    不可消除：均匀替换即使只改少数音，平均跳幅也在 9 半音以上；邻近替换改得再多，
    跳幅也小得多（epsilon 混入的全局跳转只占少数）。若强行按“改动比例 + 平均偏移”
    同时匹配，邻近机制会被全部推到最大时间步，映射失去分辨率。
    因此这里按改动比例对齐档位，把平均偏移和方向损坏的差异作为残差如实报告——
    这两项本身就是研究问题①要比较的对象，不该被校准抹平。

    stats_by_mechanism: {"uniform": {t: damage_stats}, "local": {t: damage_stats}}
    reference_levels: 匹配测试使用的 6 个档位（以 uniform 的时间步表示）

    做法：把每个统计量在全部候选时间步上标准化，再取欧氏距离最近的一步。
    返回每个参考档位对应的 local 时间步，以及三项残差（原值之差），
    残差大的档位提示两种机制在该损坏程度下并不可比，报告时要说明。
    """
    uniform, local = stats_by_mechanism["uniform"], stats_by_mechanism["local"]
    pool = {}
    for key in match_keys:
        values = [s[key] for table in (uniform, local) for s in table.values()]
        lo, hi = min(values), max(values)
        pool[key] = (lo, hi if hi > lo else lo + 1.0)

    def vec(stats):
        return [
            (stats[key] - pool[key][0]) / (pool[key][1] - pool[key][0])
            for key in match_keys
        ]

    mapping, per_level = {}, []
    for t_ref in reference_levels:
        if t_ref not in uniform:
            raise ValueError(f"参考档位 {t_ref} 不在 uniform 候选里")
        target = vec(uniform[t_ref])
        best = min(
            local.items(),
            key=lambda item: (math.dist(vec(item[1]), target), item[0]),
        )
        t_local, stats_local = best
        mapping[t_ref] = t_local
        per_level.append(
            {
                "uniform_t": t_ref,
                "local_t": t_local,
                "distance": math.dist(vec(stats_local), target),
                "residual": {
                    key: stats_local[key] - uniform[t_ref][key] for key in STAT_KEYS
                },
            }
        )
    return {
        "mapping": {str(k): v for k, v in mapping.items()},
        "per_level": per_level,
        "stat_scales": {k: list(v) for k, v in pool.items()},
        "note": "映射只在验证集上确定；残差大的档位不得用于强制的优劣结论。",
    }


def matched_matrix(model_names=("uniform", "local"), mechanisms=("uniform", "local")):
    """匹配 / 不匹配的四种组合。

    返回 [(模型机制, 输入机制, 是否匹配)]。
    """
    out = []
    for model in model_names:
        for mech in mechanisms:
            out.append((model, mech, model == mech))
    return out
