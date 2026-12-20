"""Print the headline numbers from results/*.csv, to fill in README placeholders and resume bullets.

Nothing here is hard-coded: every number is read from the CSVs written by the figure
scripts. If you re-run an experiment, re-run this and update the text that quotes it.

Run:  python experiments/summarize_results.py
"""

from settings import RESULTS

from neural_qec.evaluate import read_results_csv
from neural_qec.stats import paired_ratio_interval

HEADLINE_P = 0.005


def summarize(csv_name: str, ref_name: str = "MWPM") -> None:
    """Print one results CSV as a table, one block per distance, with ratios to `ref_name`.

    `ref_name` must be the decoder the CSV's vs_ref_* columns were computed against: MWPM
    for the fig3/fig4 CSVs, Correlated MWPM for paired_vs_correlated.csv.
    """
    path = RESULTS / csv_name
    if not path.exists():
        print(f"{csv_name}: not found (run the script that writes it first)\n")
        return
    all_rows = read_results_csv(path)
    for d in sorted({r["distance"] for r in all_rows}):
        rows = [r for r in all_rows if r["distance"] == d]
        _print_block(csv_name, d, rows, ref_name)


def _print_block(csv_name: str, d: int, rows: list[dict], ref_name: str) -> None:
    vs = f"vs {ref_name}"
    print(f"== {csv_name} (d = {d}) ==")
    print(f"{'p':>7} {'decoder':<16} {'shots':>10} {'errors':>7} {'LER':>10}  {'95% CI':<22} "
          f"{vs:>8}  {'paired 95% CI':<16} {'McNemar p':>9}")
    for r in sorted(rows, key=lambda r: (r["p"], r["decoder"] != ref_name)):
        both = r["errors"] - r["vs_ref_only_this"]
        ratio, lo, hi = paired_ratio_interval(r["vs_ref_only_this"], r["vs_ref_only_ref"], both)
        print(f"{r['p']:>7} {r['decoder']:<16} {r['shots']:>10} {r['errors']:>7} {r['ler']:>10.3e}  "
              f"[{r['ci_low']:.2e}, {r['ci_high']:.2e}]  {ratio:>8.3f}  [{lo:.3f}, {hi:.3f}]   "
              f"{r['vs_ref_p_value']:>9.2g}")
    print()
    print(f"Headline at p = {HEADLINE_P}:")
    ref = next(r for r in rows if r["decoder"] == ref_name and r["p"] == HEADLINE_P)
    for r in rows:
        if r["p"] != HEADLINE_P or r["decoder"] == ref_name:
            continue
        change = 100 * (1 - r["ler"] / ref["ler"])
        word = "lower" if change > 0 else "higher"
        print(f"  {r['decoder']}: LER {r['ler']:.3e} vs {ref_name} {ref['ler']:.3e} -> {abs(change):.1f}% {word} "
              f"(McNemar p = {r['vs_ref_p_value']:.2g})")
    print()


#: Paired comparisons worth reading in the miscalibrated-noise experiment (decoder, reference).
FIG6_COMPARISONS = [
    ("MWPM (nominal)", "MWPM (true noise)"),          # what miscalibration costs matching
    ("MWPM (calibrated)", "MWPM (true noise)"),       # how much recalibration recovers
    ("{net} (uniform-trained)", "{net} (device-trained)"),  # what miscalibration costs the network
    ("{net} (device-trained)", "MWPM (calibrated)"),
    ("{net} (device-trained)", "Corr. MWPM (nominal)"),
    ("{net} (device-trained)", "Corr. MWPM (true noise)"),
]


#: Paired comparisons worth reading in the fluctuating-defect experiment.
FIG7_COMPARISONS = [
    ("MWPM (calibrated)", "MWPM (nominal)"),              # does recalibration help? (it can only learn the average)
    ("Corr. MWPM (knows defect)", "Corr. MWPM (avg. noise)"),  # what knowing the defect is worth to matching
    ("{net} (defect-trained)", "{net} (uniform-trained)"),  # what fine-tuning on defect shots buys
    ("{net} (defect-trained)", "Corr. MWPM (avg. noise)"),  # vs the best static matcher
    ("{net} (defect-trained)", "Corr. MWPM (knows defect)"),  # vs the oracle
]


def summarize_pairs(distance: int, net: str, stem: str = "fig6_miscalibrated", comparisons=None) -> None:
    """Print selected paired comparisons from results/<stem>_d<d>_pairs.csv."""
    comparisons = comparisons or FIG6_COMPARISONS
    path = RESULTS / f"{stem}_d{distance}_pairs.csv"
    if not path.exists():
        print(f"{path.name}: not found (run {stem}.py --distance {distance} first)\n")
        return
    import csv

    with path.open() as f:
        rows = list(csv.DictReader(f))
    print(f"== {path.name}: paired ratios (decoder / reference) on the same shots ==")
    for a, b in comparisons:
        a, b = a.format(net=net), b.format(net=net)
        print(f"  {a}  vs  {b}")
        for r in rows:
            if r["decoder"] == a and r["reference"] == b:
                print(f"    p = {float(r['p']):<7} ratio {float(r['ratio']):.3f} "
                      f"[{float(r['ratio_lo']):.3f}, {float(r['ratio_hi']):.3f}]  McNemar p = {float(r['mcnemar_p']):.2g}")
    print()


if __name__ == "__main__":
    for name in ("fig3_compare_d3.csv", "fig4_compare_d5.csv"):
        summarize(name)
    # Same shots as fig3/fig4, re-decoded with correlated matching as the reference
    # (written by experiments/paired_vs_correlated.py).
    summarize("paired_vs_correlated.csv", ref_name="Correlated MWPM")
    # Miscalibrated device (written by experiments/fig6_miscalibrated.py).
    for d, net in ((3, "MLP"), (5, "CNN")):
        summarize(f"fig6_miscalibrated_d{d}.csv", ref_name="Corr. MWPM (true noise)")
        summarize_pairs(d, net)
    # Fluctuating defects (written by experiments/fig7_defects.py).
    for d, net in ((3, "MLP"), (5, "CNN")):
        summarize(f"fig7_defects_d{d}.csv", ref_name="Corr. MWPM (avg. noise)")
        summarize_pairs(d, net, stem="fig7_defects", comparisons=FIG7_COMPARISONS)
