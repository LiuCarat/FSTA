"""Memory ablation with the shared simulation cross-validation pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from MemoryEC import sim_main


OUTPUTS = Path(__file__).resolve().parents[1] / "outputs" / "ablation" / "memory"
VARIANTS = {
    "no_memory": "none",
    "shared_memory": "shared",
    "fixed_memory": "fixed",
    "adaptive_memory": "adaptive",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", choices=tuple(VARIANTS), nargs="+", default=list(VARIANTS))
    return sim_main.parse_args(argv, parser=parser)


def main(args: argparse.Namespace | None = None) -> None:
    args = args or parse_args()
    if "fixed_memory" in args.variants and args.memory_slots < 3:
        raise ValueError("Fixed relational memory needs at least three slots")
    experiments = []
    for variant in dict.fromkeys(args.variants):
        for seed in dict.fromkeys(args.seeds):
            options = vars(args).copy()
            options.pop("variants")
            options.update(seeds=[seed], query_mode="hybrid", memory_variant=VARIANTS[variant])
            experiment_args = argparse.Namespace(**options)
            directory = OUTPUTS / variant / f"seed_{seed}" / sim_main.experiment_name(experiment_args)
            if directory.exists():
                raise FileExistsError(f"Ablation output already exists; move it before rerunning: {directory}")
            experiments.append((variant, experiment_args, directory))
    for variant, experiment_args, directory in experiments:
        print(f"\nMemory ablation: {variant}, seed={experiment_args.seeds[0]}", flush=True)
        sim_main.main(experiment_args, output_directory=directory)


if __name__ == "__main__":
    main()
