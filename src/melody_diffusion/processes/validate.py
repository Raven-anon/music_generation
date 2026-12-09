import argparse

import numpy as np

from .bundle import load_pair, write_json
from .core import build_process, corrupt_tokens

VALIDATION_SEEDS = (20261128, 20261129, 20261130)


def check_process(process, pitch_min):
    q, qbar = process.Q, process.Qbar
    K = process.K
    identity = np.eye(K)
    max_row_error = max(float(np.max(np.abs(x.sum(axis=-1) - 1))) for x in (q, qbar))
    max_column_error = max(float(np.max(np.abs(x.sum(axis=-2) - 1))) for x in (q, qbar))
    product_error = float(np.max(np.abs(qbar[1:] - qbar[:-1] @ q[1:])))
    probabilities = np.arange(1, K + 1, dtype=np.float64)
    probabilities /= probabilities.sum()
    t1_error = float(np.max(np.abs(
        process.reverse_probs(np.arange(K), np.broadcast_to(probabilities, (K, K)), 1) - probabilities
    )))
    max_tv = float(process.terminal_tv.max())
    checks = {
        "probabilities_nonnegative": bool(min(q.min(), qbar.min()) >= 0),
        "row_error_le_1e_6": max_row_error <= 1e-6,
        "uniform_stationarity": max_column_error <= 1e-6,
        "time_zero_identity": bool(np.array_equal(q[0], identity) and np.array_equal(qbar[0], identity)),
        "cumulative_product": product_error <= 1e-12,
        "terminal_tv": max_tv <= process.config.terminal_tv_max,
        "time_one_posterior": t1_error <= 1e-12,
    }
    return {
        "checks": checks,
        "K": K,
        "T": process.T,
        "max_row_error": max_row_error,
        "max_column_error": max_column_error,
        "cumulative_product_max_error": product_error,
        "time_one_posterior_max_error": t1_error,
        "max_terminal_tv": max_tv,
        "terminal_tv_by_initial_midi": dict(zip(range(pitch_min, pitch_min + K), process.terminal_tv.tolist())),
    }


def check_toy(mechanism):
    config = dict(mechanism=mechanism, T=6, beta_start=0.25, beta_end=0.60)
    if mechanism == "local":
        config["epsilon"] = 0.10
    toy = build_process(config, 5)
    K = toy.K
    p = np.array([0.18, 0.02, 0.31, 0.27, 0.22])
    loop_error = 0.0
    for t in range(1, toy.T + 1):
        for b in range(K):
            expected = np.zeros(K)
            for a in range(K):
                joint = np.array([toy.Qbar[t - 1, a, c] * toy.Q[t, c, b] for c in range(K)])
                expected += p[a] * joint / sum(joint)
            loop_error = max(loop_error, float(np.max(np.abs(toy.reverse_probs(b, p, t) - expected))))

    n = 30000
    t = 6
    start = np.full(n, 0)
    direct = toy.corrupt(start, t, np.random.default_rng(VALIDATION_SEEDS[0]))
    traced = toy.trajectory(start, t, np.random.default_rng(VALIDATION_SEEDS[1]))[-1]
    target = toy.Qbar[t, 0]
    direct_freq = np.bincount(direct, minlength=K) / n
    traced_freq = np.bincount(traced, minlength=K) / n
    sigma = np.sqrt(target * (1 - target) / n)
    # Simultaneous five-standard-error bounds plus a small discrete-count margin.
    tolerance = 5 * sigma + 1 / n
    tokens = np.array([[2, 1, 0, 4, 1, 6], [0, 2, 1, 0, 3, 3]])
    noisy = corrupt_tokens(toy, tokens, [0, t], np.random.default_rng(VALIDATION_SEEDS[2]))
    return {
        "checks": {
            "posterior_by_enumeration": loop_error <= 1e-12,
            "direct_sampling_frequency": bool(np.all(np.abs(direct_freq - target) <= tolerance)),
            "trajectory_sampling_frequency": bool(np.all(np.abs(traced_freq - target) <= tolerance)),
            "direct_vs_trajectory_frequency": bool(
                np.all(np.abs(direct_freq - traced_freq) <= 5 * np.sqrt(2) * sigma + 2 / n)
            ),
            "fixed_rhythm": bool(np.array_equal(noisy >= 2, tokens >= 2)
                                 and np.array_equal(noisy[tokens < 2], tokens[tokens < 2])),
            "time_zero_tokens_unchanged": bool(np.array_equal(noisy[0], tokens[0])),
        },
        "enumerated_cases": K * toy.T,
        "enumeration_max_error": loop_error,
        "draws_per_method": n,
        "seeds": list(VALIDATION_SEEDS),
        "expected_distribution": target.tolist(),
        "direct_distribution": direct_freq.tolist(),
        "trajectory_distribution": traced_freq.tolist(),
        "frequency_tolerance_by_pitch": tolerance.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description="Validate built matrices and seeded algorithm checks.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    pair = load_pair(args.root)
    checks = {}
    for name, (process, metadata) in pair.items():
        checks[name] = {
            "bundle": check_process(process, metadata["pitch_min"]),
            "toy": check_toy(name),
            "config_sha256": metadata["config_sha256"],
            "matrix_sha256": metadata["matrices_sha256"],
            "vocabulary_sha256": metadata["vocabulary_sha256"],
            "provisional_vocabulary": metadata["provisional"],
            "synthetic_vocabulary": metadata["synthetic"],
        }
    passed = all(all(entry[section]["checks"].values()) for entry in checks.values()
                 for section in ("bundle", "toy"))
    write_json(args.out, {"schema_version": "1.0", "passed": passed, "mechanisms": checks})
    if not passed:
        raise SystemExit("At least one process check failed")
    print("Both mechanisms passed matrix and toy sampling/posterior checks.")


if __name__ == "__main__":
    main()
