"""Hybrid Query ablation using the shared simulation training and evaluation pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from MemoryEC import main_Sim


OUTPUTS = Path(__file__).resolve().parents[1] / "outputs" / "ablation" / "query"
VARIANTS = {
    "full": "hybrid",
    "without_raw_lag": "interaction",
    "without_temporal_interaction": "lag",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", choices=tuple(VARIANTS), nargs="+", default=list(VARIANTS))
    return main_Sim.parse_args(argv, parser=parser)


def main(args: argparse.Namespace | None = None) -> None:
    args = args or parse_args()
    experiments = []
    for variant in dict.fromkeys(args.variants):
        options = vars(args).copy()
        options.pop("variants")
        options["query_mode"] = VARIANTS[variant]
        experiment_args = argparse.Namespace(**options)
        directory = OUTPUTS / variant / main_Sim.experiment_name(experiment_args)
        if directory.exists():
            raise FileExistsError(f"Ablation output already exists; move it before rerunning: {directory}")
        experiments.append((variant, experiment_args, directory))
    for variant, experiment_args, directory in experiments:
        print(f"\nQuery ablation: {variant}", flush=True)
        main_Sim.main(experiment_args, output_directory=directory)


if __name__ == "__main__":
    main()
