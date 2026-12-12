"""把实验汇总画成任务书 D1 要求的图。

图 1：两种噪声下的旋律损坏曲线
图 2：匹配测试的恢复曲线
图 3：交叉测试与简单基线比较
图 4：按原始音程大小分组的恢复率
图 5：真实数据与两类生成结果的音程分布
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from statistics import mean

# 字体与配置缓存写到可写目录，避免只读 HOME 下的告警
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mplcache"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# 中文字体；找不到时退回 DejaVu（图里会缺字，但不会中断实验）
matplotlib.rcParams["font.sans-serif"] = [
    "PingFang SC", "Hiragino Sans GB", "Heiti SC", "Arial Unicode MS",
    "Noto Sans CJK SC", "SimHei", "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False

from melody_diffusion.metrics import INTERVAL_BUCKETS  # noqa: E402

COLORS = {"uniform": "#1f77b4", "local": "#d62728"}
LABELS = {"uniform": "任意音高（uniform）", "local": "邻近音高（local）"}
MODEL_LABELS = {"uniform": "均匀机制模型", "local": "邻近机制模型"}


def _pick(summaries, **cond):
    for row in summaries:
        if all(row.get(k) == v for k, v in cond.items()):
            return row
    return None


def fig_damage(path, damage, levels):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for mech, rows in damage.items():
        key = next(iter(rows))
        xs = [t for t in levels if t in rows]
        ys = [rows[t]["changed_fraction"] for t in xs]
        ax.plot(xs, ys, marker="o", ms=3, color=COLORS.get(mech), label=LABELS.get(mech, mech))
    ax.set_xlabel("时间步 t")
    ax.set_ylabel("实际改动比例")
    ax.set_title("图1 两种噪声下的旋律损坏曲线")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_matched(path, summaries, levels):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for model in ("uniform", "local"):
        xs, ys = [], []
        for t in levels:
            row = _pick(summaries, condition="matched", model=model,
                        input_mechanism=model, level_t=t)
            if row and row["pitch_accuracy"] is not None:
                xs.append(t)
                ys.append(row["pitch_accuracy"])
        ax.plot(xs, ys, marker="o", ms=3, color=COLORS[model],
                label=f"{MODEL_LABELS[model]}（匹配）")
    xs, ys = [], []
    for t in levels:
        row = _pick(summaries, condition="baseline", model="baseline_keep",
                    input_mechanism="uniform", level_t=t)
        if row and row["pitch_accuracy"] is not None:
            xs.append(t)
            ys.append(row["pitch_accuracy"])
    ax.plot(xs, ys, "k--", marker="s", ms=3, label="基线一：原样保留输入")
    ax.set_xlabel("时间步 t")
    ax.set_ylabel("音高准确率")
    ax.set_title("图2 匹配测试的恢复曲线")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_cross(path, summaries, levels):
    picks = [levels[0], levels[len(levels) // 2], levels[-1]]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    labels, series = [], {}
    for t in picks:
        labels.append(f"t={t}")
        for model in ("uniform", "local"):
            for mech in ("uniform", "local"):
                cond = "matched" if model == mech else "cross"
                row = _pick(summaries, condition=cond, model=model,
                            input_mechanism=mech, level_t=t)
                key = f"{MODEL_LABELS[model]}/{LABELS[mech].split('（')[0]}"
                series.setdefault(key, []).append(
                    row["pitch_accuracy"] if row else None)
        for name in ("baseline_keep", "baseline_smooth"):
            row = _pick(summaries, condition="baseline", model=name,
                        input_mechanism="uniform", level_t=t)
            series.setdefault(
                "基线一：原样保留" if name == "baseline_keep" else "基线二：邻音中位数平滑",
                []).append(row["pitch_accuracy"] if row else None)
    idx = range(len(labels))
    width = 0.1
    for k, (name, vals) in enumerate(series.items()):
        offs = [i + (k - len(series) / 2) * width for i in idx]
        ax.bar(offs, [v if v is not None else 0 for v in vals], width=width, label=name)
    ax.set_xticks(list(idx))
    ax.set_xticklabels(labels)
    ax.set_ylabel("音高准确率")
    ax.set_title("图3 交叉测试与简单基线比较")
    ax.legend(fontsize=6, ncol=2)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_grouped(path, summaries, levels):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    # 用中档而不是最重档：最重档时输入几乎全毁，各条曲线都贴地，
    # 模型略高只是因为它输出常见小音程，不能当作恢复能力。
    heavy = levels[len(levels) // 2]
    names = {"baseline_keep": "基线一", "baseline_smooth": "基线二",
             "uniform": MODEL_LABELS["uniform"], "local": MODEL_LABELS["local"]}
    width = 0.2
    for k, (key, label) in enumerate(names.items()):
        row = _pick(summaries, condition="baseline" if key.startswith("baseline") else "matched",
                    model=key, input_mechanism="uniform" if key.startswith("baseline") else key,
                    level_t=heavy)
        vals = []
        for b in INTERVAL_BUCKETS:
            field = "grouped_" + b.replace("-", "_").replace("+", "plus")
            vals.append((row or {}).get(field) or 0)
        offs = [i + (k - 2) * width for i in range(len(INTERVAL_BUCKETS))]
        ax.bar(offs, vals, width=width, label=label)
    ax.set_xticks(range(len(INTERVAL_BUCKETS)))
    ax.set_xticklabels([f"{b} 半音" for b in INTERVAL_BUCKETS])
    ax.set_ylabel("恢复为原音程的比例")
    ax.set_title(f"图4 按原始音程分组的恢复率（参考档位 t={heavy}）")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_generation(path, gen_rows):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    groups = {"real": "真实片段", "uniform": "均匀机制生成", "local": "邻近机制生成"}
    xs, ys, ns = [], [], []
    for key, label in groups.items():
        vals = [r["mean_abs_interval"] for r in gen_rows if r["model"] == key]
        if not vals:
            continue
        xs.append(label)
        ys.append(mean(vals))
        ns.append(len(vals))
    ax.bar(xs, ys)
    for i, (y, n) in enumerate(zip(ys, ns)):
        ax.text(i, y, f"n={n}", ha="center", va="bottom", fontsize=7)
    ax.set_ylabel("平均绝对音程（半音）")
    ax.set_title("图5 生成结果与真实片段的音程分布")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_nn(path, rows):
    """图6：生成结果与训练旋律的最大相似度分布，含真实片段参照。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    groups = [("real", "真实测试片段"), ("uniform", "均匀模型生成"), ("local", "邻近模型生成")]
    data = []
    labels = []
    for key, label in groups:
        vals = [r["dtw_similarity"] for r in rows
                if r["group"] == key and r["dtw_similarity"] is not None]
        if vals:
            data.append(vals)
            labels.append(f"{label}\n(n={len(vals)})")
    if not data:
        plt.close(fig)
        return None
    ax.boxplot(data, tick_labels=labels, showmeans=True)
    ax.set_ylabel("与训练集的最大相似度")
    ax.set_title("图6 生成结果与训练旋律的最近邻相似度")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def make_figures(out_dir, summaries, damage, gen_rows, calibration, levels):
    out = Path(out_dir) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    # t=0 是“不加噪检查点”：采样器按实现直接返回输入，曲线上的 1.0 不代表模型能力，
    # 因此恢复类图只画真实加噪档位，t=0 只保留在损坏曲线与本表里作为对照。
    recover_levels = [t for t in levels if t > 0]
    paths = [
        fig_damage(out / "fig1_damage_curve.png", damage, levels),
        fig_matched(out / "fig2_matched_recovery.png", summaries, recover_levels),
        fig_cross(out / "fig3_cross_and_baselines.png", summaries, recover_levels),
        fig_grouped(out / "fig4_grouped_recovery.png", summaries, recover_levels),
    ]
    if gen_rows:
        paths.append(fig_generation(out / "fig5_generation_intervals.png", gen_rows))
    return [str(p) for p in paths]
