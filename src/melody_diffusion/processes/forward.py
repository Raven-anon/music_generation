from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
from collections import defaultdict
from pathlib import Path

import numpy as np

from .bundle import load_pair, read_json, sha256, write_bytes, write_json
from .core import corrupt_tokens

SCHEMA = "1.0"
METRIC_VERSION = "B-forward-1.0"
SPLITS = ("train", "validation", "test")
METRICS = {
    "changed_fraction": ("changed_onsets", "onsets", "Changed onset fraction"),
    "mean_abs_shift": ("abs_shift_sum", "onsets", "Mean absolute shift (semitones)"),
    "direction_damage": ("direction_errors", "intervals", "Direction disagreement"),
    "turn_change": ("turn_differences", "turn_slots", "Changed turn positions / slots"),
}


def _segmented_onsets(tokens):
    segments = []
    current = []
    for index, token in enumerate(tokens):
        if token >= 2:
            current.append(index)
        elif token == 0 and current:
            segments.append(np.array(current))
            current = []
    if current:
        segments.append(np.array(current))
    return segments


def _turns(signs):
    indices = np.flatnonzero(signs)
    changes = signs[indices[1:]] != signs[indices[:-1]]
    return set(indices[1:][changes].tolist())


def compare_tokens(reference, noisy):
    """Count structural damage with a fixed rhythm and no intervals across rests."""
    reference, noisy = np.asarray(reference), np.asarray(noisy)
    if reference.ndim != 1 or reference.shape != noisy.shape:
        raise ValueError("comparisons require equal-length one-dimensional clips")
    mask = reference >= 2
    if not np.array_equal(mask, noisy >= 2) or not np.array_equal(reference[~mask], noisy[~mask]):
        raise ValueError("noisy clip changed the onset mask, rests or holds")
    shifts = np.abs(reference[mask] - noisy[mask])
    counts = {
        "onsets": int(mask.sum()),
        "changed_onsets": int(np.count_nonzero(shifts)),
        "abs_shift_sum": int(shifts.sum()),
        "intervals": 0, "direction_errors": 0, "turn_slots": 0,
        "turn_differences": 0, "lost_turns": 0, "gained_turns": 0,
    }
    for positions in _segmented_onsets(reference):
        direction0 = np.sign(np.diff(reference[positions]))
        directiont = np.sign(np.diff(noisy[positions]))
        turn0, turnt = _turns(direction0), _turns(directiont)
        counts["intervals"] += len(direction0)
        counts["direction_errors"] += int(np.count_nonzero(direction0 != directiont))
        counts["turn_slots"] += max(len(direction0) - 1, 0)
        counts["lost_turns"] += len(turn0 - turnt)
        counts["gained_turns"] += len(turnt - turn0)
        counts["turn_differences"] += len(turn0 ^ turnt)
    return counts


def _unique_ids(entry, key):
    values = entry[key]
    if not isinstance(values, list) or any(not isinstance(x, str) or not x for x in values):
        raise ValueError(f"{key} must be a list of nonempty strings")
    if len(values) != len(set(values)):
        raise ValueError(f"{key} contains duplicate IDs")
    return set(values)


def load_clips(dataset_path, split_path, K, synthetic):
    split_file = read_json(split_path)
    if split_file.get("schema_version", SCHEMA) != SCHEMA:
        raise ValueError("unsupported split schema")
    dataset_hash = sha256(dataset_path)
    if split_file.get("dataset_sha256", dataset_hash) != dataset_hash:
        raise ValueError("clip data checksum does not match the split manifest")
    splits = split_file.get("splits", split_file)
    validation_key = "validation" if "validation" in splits else "val"
    if validation_key == "validation" and "val" in splits:
        raise ValueError("split must use only one of validation or val")
    clips = {}
    with Path(dataset_path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            clip_id = item.get("clip_id", "")
            if not all(isinstance(item.get(key), str) and item[key]
                       for key in ("clip_id", "piece_id", "group_id")) or clip_id in clips:
                raise ValueError(f"missing or duplicate clip/piece/group ID at line {number}")
            if item.get("schema_version") != SCHEMA:
                raise ValueError(f"{clip_id}: unsupported clip schema")
            if item.get("synthetic", False) is not synthetic:
                raise ValueError(f"{clip_id}: synthetic flag disagrees with experiment mode")
            tokens = item.get("tokens")
            mask = item.get("onset_mask")
            if (not isinstance(tokens, list) or len(tokens) != 64
                    or any(type(token) is not int or not 0 <= token <= K + 1 for token in tokens)):
                raise ValueError(f"{clip_id}: expected 64 valid v1 tokens")
            if (not isinstance(mask, list) or any(type(onset) is not bool for onset in mask)
                    or mask != [token >= 2 for token in tokens]):
                raise ValueError(f"{clip_id}: invalid onset_mask")
            ongoing = False
            for token in tokens:
                if token == 1 and not ongoing:
                    raise ValueError(f"{clip_id}: HOLD after a rest or at clip start")
                ongoing = token != 0
            clips[clip_id] = item
    result = {}
    seen = {key: set() for key in ("clip_id", "piece_id", "group_id")}
    for name, key in zip(SPLITS, ("train", validation_key, "test")):
        entry = splits[key]
        ids = _unique_ids(entry, "clip_ids")
        groups = _unique_ids(entry, "group_ids")
        if not ids or ids - clips.keys():
            raise ValueError(f"{name}: split is empty or references unknown clips")
        selected = [clips[clip_id] for clip_id in sorted(ids)]
        if groups != {item["group_id"] for item in selected}:
            raise ValueError(f"{name}: group list does not match its clips")
        identifiers = {"clip_id": ids, "group_id": groups,
                       "piece_id": {item["piece_id"] for item in selected}}
        for field, subset in identifiers.items():
            if seen[field] & subset:
                raise ValueError(f"{field} leakage between splits")
            seen[field].update(subset)
        result[name] = selected
    if seen["clip_id"] != clips.keys():
        raise ValueError("all clips must be assigned to a split")
    return result


def expected_damage(pair, clips):
    # Conditional exact expectations on validation pitches, independent of RNG.
    K = pair["uniform"][0].K
    tokens = np.array([item["tokens"] for item in clips])
    source = np.bincount(tokens[tokens >= 2] - 2, minlength=K)
    if not source.sum():
        raise ValueError("validation split has no pitch onsets for level calibration")
    frequency = source / source.sum()
    offsets = np.abs(np.arange(K)[:, None] - np.arange(K))
    profile = {}
    for name, (process, _) in pair.items():
        change = (1 - process.Qbar.diagonal(axis1=1, axis2=2)) @ frequency
        shift = np.einsum("tab,ab,a->t", process.Qbar, offsets, frequency)
        profile[name] = np.column_stack((change, shift))
    return profile


def choose_timepoints(profile):
    shared = (profile["uniform"][:, 0] + profile["local"][:, 0]) / 2
    T = len(shared) - 1
    if T < 5:
        raise ValueError("at least five steps are required for six distinct timepoints")
    chosen = [0]
    for index in range(1, 5):
        lower, upper = chosen[-1] + 1, T - (5 - index)
        target = shared[-1] * index / 5.0
        chosen.append(lower + int(np.argmin(np.abs(shared[lower:upper + 1] - target))))
    return chosen + [T]


def match_timepoints(profile, timepoints):
    pooled = np.concatenate(list(profile.values()))
    scale = pooled.std(axis=0)
    # A constant damage dimension contributes zero distance.
    scale = np.where(scale > 0, scale, 1.0)
    rows = []
    for source, target in (("uniform", "local"), ("local", "uniform")):
        for t in timepoints:
            ref = profile[source][t]
            distances = np.linalg.norm((profile[target] - ref) / scale, axis=1)
            match = int(np.argmin(distances))
            residual = profile[target][match] - ref
            rows.append({
                "source_noise": source, "model_process": target, "source_t": t,
                "reverse_t": match, "standardized_distance": float(distances[match]),
                "changed_fraction_delta": float(residual[0]),
                "mean_abs_shift_delta": float(residual[1]),
            })
    return scale.tolist(), rows


def _seeded_rng(seed, clip_id):
    # Stable across Python sessions and independent of row order.
    digest = hashlib.sha256(clip_id.encode("utf-8")).digest()
    words = [int.from_bytes(digest[i:i + 4], "little") for i in range(0, len(digest), 4)]
    return np.random.default_rng(np.random.SeedSequence([seed, *words]))


def measure(pair, clips, timepoints, seeds, split, synthetic):
    for name, (process, _) in pair.items():
        for time in timepoints:
            for clip in clips:
                source = np.asarray(clip["tokens"], dtype=np.int64)
                for seed in seeds:
                    noisy = corrupt_tokens(process, source, time, _seeded_rng(seed, clip["clip_id"]))
                    yield {
                        "metric_version": METRIC_VERSION,
                        "synthetic": str(synthetic).lower(),
                        "split": split, "mechanism": name, "t": time, "noise_seed": seed,
                        **{key: clip[key] for key in ("clip_id", "piece_id", "group_id")},
                        **compare_tokens(source, noisy),
                    }


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["mechanism"], row["t"]].append(row)
    summary = []
    for (mechanism, t), samples in groups.items():
        ident = {
            "metric_version": METRIC_VERSION, "synthetic": samples[0]["synthetic"],
            "split": samples[0]["split"], "mechanism": mechanism, "t": t,
            "clips": len({row["clip_id"] for row in samples}),
            "groups": len({row["group_id"] for row in samples}),
            "clip_draws": len(samples),
        }
        for metric, (numerator, denominator, _) in METRICS.items():
            num = sum(row[numerator] for row in samples)
            den = sum(row[denominator] for row in samples)
            summary.append({
                **ident, "metric_name": metric, "value": num / den if den else None,
                "numerator": num, "denominator": den,
                "missing_reason": "" if den else f"no_{denominator}",
            })
    return summary


def _write_csv(path, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_bytes(path, buffer.getvalue().encode("utf-8"))


def plot_summary(path, summary, *, synthetic, split):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 8), layout="constrained")
    axes = fig.subplots(2, 4)
    rates = {(row["mechanism"], row["t"]): row["value"] for row in summary
             if row["metric_name"] == "changed_fraction"}
    for col, (metric, (_, _, label)) in enumerate(METRICS.items()):
        for mechanism, color, marker in (("uniform", "#345895", "o"), ("local", "#B75031", "s")):
            samples = [row for row in summary if row["metric_name"] == metric
                       and row["mechanism"] == mechanism]
            times = [row["t"] for row in samples]
            values = [row["value"] for row in samples]
            axes[0, col].plot(times, values, color=color, marker=marker, label=mechanism)
            axes[1, col].plot([rates[mechanism, t] for t in times], values,
                              color=color, marker=marker)
        axes[0, col].set_title(label, fontsize=10)
        axes[0, col].set_xscale("symlog", linthresh=4)
        axes[0, col].set_xticks(times, labels=[str(time) for time in times])
        axes[0, col].set_xlabel("Shared timestep (symlog)")
        axes[1, col].set_xlabel("Observed changed onset fraction")
        for axis in axes[:, col]:
            axis.grid(alpha=0.25)
            axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, loc="best")
    mode = "SYNTHETIC SMOKE TEST" if synthetic else "MELODY DATA"
    fig.suptitle(f"Forward pitch damage | {split} split | {mode}", fontweight="bold")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=160)
    write_bytes(path, buffer.getvalue())


def main():
    parser = argparse.ArgumentParser(description="Calibrate forward levels on validation and apply to test.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", required=True, help="Split manifest JSON")
    parser.add_argument("--stage", required=True, choices=("calibrate", "test"))
    parser.add_argument("--calibration", required=True, help="Path to frozen calibration JSON")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Calibration stage only; defaults to three independent seed IDs")
    args = parser.parse_args()
    pair = load_pair(args.root)
    for _, meta in pair.values():
        if meta["synthetic"] is not args.synthetic or (meta["provisional"] and not args.synthetic):
            parser.error("bundle must match the synthetic flag; formal data requires a frozen vocabulary")
    K = pair["uniform"][0].K
    clips = load_clips(args.dataset, args.split, K, args.synthetic)
    provenance = {
        "schema_version": SCHEMA,
        "metric_version": METRIC_VERSION,
        "synthetic": args.synthetic,
        "dataset_sha256": sha256(args.dataset),
        "split_sha256": sha256(args.split),
        "processes": {name: {key: meta[key] for key in ("config_sha256", "vocabulary_sha256", "matrices_sha256")}
                      for name, (_, meta) in pair.items()},
    }
    if args.stage == "calibrate":
        seeds = [101, 102, 103] if args.seeds is None else args.seeds
        if len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
            parser.error("seeds must be distinct nonnegative integers")
        split_name = "validation"
        profile = expected_damage(pair, clips[split_name])
        timepoints = choose_timepoints(profile)
        scale, matches = match_timepoints(profile, timepoints)
        calibration = {
            **provenance, "level_source": "validation", "timepoints": timepoints, "seeds": seeds,
            "matching_standard_deviations": scale, "validation_clips": len(clips[split_name]),
            "validation_groups": len({clip["group_id"] for clip in clips[split_name]}),
        }
        _write_csv(args.out / "level_mapping.csv", matches)
        _write_csv(args.out / "expected_damage.csv", [
            {"mechanism": name, "t": t, "expected_changed_fraction": row[0],
             "expected_mean_abs_shift": row[1]}
            for name, curve in profile.items() for t, row in enumerate(curve)
        ])
    else:
        if args.seeds is not None:
            parser.error("test must use seeds frozen by calibration")
        split_name = "test"
        calibration = read_json(args.calibration)
        if calibration.get("level_source") != "validation" or any(
            calibration.get(key) != value for key, value in provenance.items()
        ):
            raise ValueError("calibration does not match the current inputs and process hashes")
        timepoints, seeds = calibration["timepoints"], calibration["seeds"]
        if (len(timepoints) != 6 or sorted(set(timepoints)) != timepoints
                or timepoints[0] != 0 or timepoints[-1] != pair["uniform"][0].T):
            raise ValueError("frozen levels must be six unique increasing steps including 0 and T")
        if not seeds or len(set(seeds)) != len(seeds) or any(type(seed) is not int or seed < 0 for seed in seeds):
            raise ValueError("invalid frozen seed list")

    rows = list(measure(pair, clips[split_name], timepoints, seeds, split_name, args.synthetic))
    summary = summarize(rows)
    _write_csv(args.out / "sample_counts.csv", rows)
    _write_csv(args.out / "summary.csv", summary)
    plot_summary(args.out / "forward_damage.png", summary, synthetic=args.synthetic, split=split_name)
    if args.stage == "calibrate":
        write_json(args.calibration, calibration)
    write_json(args.out / "run.json", {
        **provenance, "split": split_name, "timepoints": timepoints, "seeds": seeds,
        "clips": len(clips[split_name]), "sample_rows": len(rows),
        "calibration_sha256": sha256(args.calibration), "python": platform.python_version(),
        "numpy": np.__version__, "device": "cpu", "rng": "NumPy default_rng (PCG64), seed plus clip ID hash",
        "outputs": {path.name: sha256(path) for path in [
            args.out / "sample_counts.csv", args.out / "summary.csv", args.out / "forward_damage.png",
            *([args.out / "level_mapping.csv", args.out / "expected_damage.csv"]
              if args.stage == "calibrate" else []),
        ]},
    })
    print(f"{split_name}: {len(clips[split_name])} clips, {len(rows)} seeded samples, levels {timepoints}")


if __name__ == "__main__":
    main()
