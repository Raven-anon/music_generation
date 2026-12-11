import argparse

from .bundle import make_bundle


def main():
    parser = argparse.ArgumentParser(description="Build and verify a pitch diffusion process.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    metadata = make_bundle(args.config, args.vocab, args.out)
    print(f"{metadata['config']['mechanism']}: K={metadata['K']}, "
          f"T={metadata['config']['T']}, max terminal TV={metadata['terminal_tv_max_observed']:.8g}")


if __name__ == "__main__":
    main()
