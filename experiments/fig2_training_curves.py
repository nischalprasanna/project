"""Figure 2: validation logical error rate during training, against the matching baselines.

Reads results/training_<kind>_d<d>.csv (written by train_decoder.py) and draws, for each
distance, validation LER vs number of training shots seen. Horizontal lines show MWPM and
correlated MWPM on the *same* validation shots, so you can see when (and whether) the
network catches up.

Run:     python experiments/fig2_training_curves.py
Writes:  results/fig2_training_curves.png and results/fig2_matching_on_validation.csv
"""

import csv

import matplotlib.pyplot as plt
import numpy as np

from settings import RESULTS

from neural_qec.circuits import make_memory_circuit
from neural_qec.matching import MatchingDecoder
from neural_qec.plotting import save, style_for
from neural_qec.sampling import sample_shots
from neural_qec.stats import wilson_interval
from neural_qec.train import TrainConfig

PNG = RESULTS / "fig2_training_curves.png"
CSV = RESULTS / "fig2_matching_on_validation.csv"


def read_log(path):
    with open(path) as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def matching_on_validation(distance: int) -> dict[str, tuple[float, float, float]]:
    """MWPM and correlated MWPM on exactly the validation shots that training used."""
    cfg = TrainConfig(distance=distance)
    circuit = make_memory_circuit(distance, cfg.val_p)
    det, obs = sample_shots(circuit, cfg.val_shots, seed=cfg.val_seed)
    out = {}
    for dec in (MatchingDecoder(circuit), MatchingDecoder(circuit, correlated=True)):
        k = int(np.any(dec.decode(det) != obs, axis=1).sum())
        out[dec.name] = (k / cfg.val_shots, *wilson_interval(k, cfg.val_shots))
    return out


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    rows = []
    for ax, d in zip(axes, (3, 5)):
        baselines = matching_on_validation(d)
        for name, (ler, lo, hi) in baselines.items():
            ax.axhline(ler, linestyle="--", color=style_for(name)["color"], label=f"{name} (exact noise model)")
            ax.axhspan(lo, hi, color=style_for(name)["color"], alpha=0.12)
            rows.append(dict(distance=d, decoder=name, val_p=TrainConfig().val_p, ler=ler, ci_low=lo, ci_high=hi))
        for kind, label in (("mlp", "MLP"), ("cnn", "CNN")):
            path = RESULTS / f"training_{kind}_d{d}.csv"
            if not path.exists():
                continue
            log = read_log(path)
            x = [r["samples"] for r in log]
            y = [r["val_ler"] for r in log]
            err = [[r["val_ler"] - r["val_ci_low"] for r in log], [r["val_ci_high"] - r["val_ler"] for r in log]]
            st = style_for(label)
            ax.errorbar(x, y, yerr=err, label=label, color=st["color"], marker=st["marker"], markersize=3, capsize=2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Training shots seen")
        ax.set_ylabel(f"Validation LER at p = {TrainConfig().val_p}")
        ax.set_title(f"d = {d}: training progress")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    save(fig, PNG)
    with open(CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
