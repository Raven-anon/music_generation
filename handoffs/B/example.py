"""Run a single forward sample and reverse probability step for C."""
import argparse

import numpy as np

from melody_diffusion.processes import corrupt_tokens
from melody_diffusion.processes.bundle import load_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="artifacts/processes/candidate_k37")
    args = parser.parse_args()
    rng = np.random.default_rng(17)
    tokens = np.array([2, 1, 4, 0, 5, 1])
    onset_mask = tokens >= 2
    time = 10
    for name, (process, _) in load_pair(args.root).items():
        noisy = corrupt_tokens(process, tokens, time, rng, onset_mask=onset_mask)
        current_pitch = noisy[onset_mask] - 2
        # Dummy predictions illustrate the interface independently of training.
        p_x0 = np.broadcast_to(process.terminal_prior, (current_pitch.size, process.K))
        distributions = process.reverse_probs(current_pitch, p_x0, time)
        np.testing.assert_allclose(distributions.sum(axis=-1), 1, atol=1e-12)
        initial = tokens.copy()
        initial[onset_mask] = rng.choice(process.K, size=onset_mask.sum(), p=process.terminal_prior) + 2
        np.testing.assert_array_equal(initial[~onset_mask], tokens[~onset_mask])
        print(f"{name}: t={time}, noisy={noisy.tolist()}, reverse shape={distributions.shape}, "
              f"terminal sample={initial.tolist()}")


if __name__ == "__main__":
    main()
