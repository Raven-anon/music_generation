import argparse
import csv
import io
from dataclasses import replace

from .bundle import read_config, read_json, vocabulary_shape, write_bytes
from .core import build_process


def main():
    parser = argparse.ArgumentParser(description="Compare shared T candidates on the same vocabulary.")
    parser.add_argument("--uniform-config", required=True)
    parser.add_argument("--local-config", required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", nargs="+", type=int, default=[100, 200, 300, 350])
    args = parser.parse_args()
    low, _, K = vocabulary_shape(read_json(args.vocab))
    configs = [read_config(path) for path in (args.uniform_config, args.local_config)]
    u, l = configs
    if (u.mechanism, l.mechanism) != ("uniform", "local"):
        parser.error("expected uniform and local configs respectively")
    if (u.beta_start, u.beta_end, u.terminal_tv_max) != (l.beta_start, l.beta_end, l.terminal_tv_max):
        parser.error("beta endpoints and TV thresholds must be shared")
    if any(t < 1 for t in args.steps):
        parser.error("candidate T values must be positive")
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["T", "mechanism", "K", "beta_start", "beta_end", "epsilon",
                     "max_terminal_tv", "worst_initial_midi", "threshold", "passed"])
    passing = []
    for t in sorted(set(args.steps)):
        both_pass = True
        for config in configs:
            process = build_process(replace(config, T=t), K)
            worst = process.terminal_tv.max()
            passed = bool(worst <= config.terminal_tv_max)
            both_pass &= passed
            writer.writerow([t, config.mechanism, K, config.beta_start, config.beta_end,
                             config.epsilon, float(worst), low + int(process.terminal_tv.argmax()),
                             config.terminal_tv_max, str(passed).lower()])
        if both_pass:
            passing.append(t)
    write_bytes(args.out, buffer.getvalue().encode("utf-8"))
    if not passing:
        parser.exit(1, "No shared T passed; increase T and rerun.\n")
    print(f"First passing shared T from the tested candidates: {passing[0]}")


if __name__ == "__main__":
    main()
