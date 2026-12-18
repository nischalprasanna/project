"""Figure 1: matching baseline, logical error rate vs physical error rate for d = 3, 5, 7.

What to look for (LEARNING.md section 8 explains how to read it):
* Below the threshold, a larger distance gives a *lower* logical error rate.
* Above the threshold, a larger distance makes things *worse*.
* The curves cross near the threshold. In our run, the MWPM curves cross at about
  0.64% to 0.77% (the crossing drifts with distance, a finite-size effect).
* At low p the slope on a log-log plot is about (d + 1) / 2, the minimum number of
  faults needed to cause a logical error.

Run:     python experiments/fig1_matching_threshold.py           (simulate + plot, about 5 min)
         python experiments/fig1_matching_threshold.py --plot    (re-plot from the CSV only)
Writes:  results/fig1_matching_threshold.csv and .png
"""

import sys

import matplotlib.pyplot as plt

from settings import EVAL_BATCH, MATCHING_DISTANCES, MAX_ERRORS, MAX_SHOTS, P_SWEEP, RESULTS, test_seed

from neural_qec.circuits import make_memory_circuit
from neural_qec.evaluate import evaluate_decoders, read_results_csv, write_results_csv
from neural_qec.matching import MatchingDecoder
from neural_qec.plotting import DISTANCE_COLORS, errorbar_ler, log_axes, save

CSV = RESULTS / "fig1_matching_threshold.csv"
PNG = RESULTS / "fig1_matching_threshold.png"


def run() -> None:
    results = []
    for d in MATCHING_DISTANCES:
        for p in P_SWEEP:
            circuit = make_memory_circuit(d, p)
            decoders = [MatchingDecoder(circuit), MatchingDecoder(circuit, correlated=True)]
            res = evaluate_decoders(
                circuit, decoders, distance=d, p=p, max_shots=MAX_SHOTS[d],
                max_errors=MAX_ERRORS, batch_size=EVAL_BATCH, seed=test_seed(d, p),
            )
            for r in res:
                print(f"d={d} p={p:<7} {r.decoder:<16} shots={r.shots:>9} errors={r.errors:>5} "
                      f"LER={r.ler:.3e} [{r.ci_low:.2e}, {r.ci_high:.2e}]", flush=True)
            results += res
    write_results_csv(CSV, results)


def plot() -> None:
    rows = read_results_csv(CSV)
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    for d in MATCHING_DISTANCES:
        for name, ls in (("MWPM", "-"), ("Correlated MWPM", "--")):
            sel = [r for r in rows if r["distance"] == d and r["decoder"] == name]
            errorbar_ler(ax, sel, f"d={d} {name}", color=DISTANCE_COLORS[d], linestyle=ls,
                         marker="o" if name == "MWPM" else "s")
    log_axes(ax)
    ax.set_title("Matching baselines (rotated surface code, rounds = d)", fontsize=11)
    ax.legend(fontsize=8, ncol=2)
    save(fig, PNG)


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        run()
    plot()
