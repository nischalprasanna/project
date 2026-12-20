"""Supporting table: neural decoders vs *correlated* matching, paired on the exact Figure 3/4 test shots.

Figures 3 and 4 compare every decoder against plain MWPM. This script answers the
follow-up question "does the network beat the *stronger* baseline?" with the same paired
statistics. It re-draws exactly the same shots (same seed, same batch size, and the same
shot count as the figure's CSV), decodes them with correlated MWPM and the neural decoders,
and uses correlated MWPM as the reference.

Run:     python experiments/paired_vs_correlated.py      (about 10 min, mostly the d=5 CNN)
Writes:  results/paired_vs_correlated.csv
Prints:  one line per (d, p, network) with the LER ratio to correlated MWPM, its paired 95% interval
         and the McNemar p-value.
"""

from compare_common import load_neural_decoders
from settings import EVAL_BATCH, RESULTS, test_seed

from neural_qec.circuits import make_memory_circuit
from neural_qec.evaluate import evaluate_decoders, read_results_csv, write_results_csv
from neural_qec.matching import MatchingDecoder
from neural_qec.stats import paired_ratio_interval

SOURCES = {3: RESULTS / "fig3_compare_d3.csv", 5: RESULTS / "fig4_compare_d5.csv"}
OUT = RESULTS / "paired_vs_correlated.csv"


def main() -> None:
    results = []
    for d, src in SOURCES.items():
        neural = load_neural_decoders(d)
        shots_by_p = {r["p"]: r["shots"] for r in read_results_csv(src) if r["decoder"] == "MWPM"}
        for p, shots in sorted(shots_by_p.items()):
            circuit = make_memory_circuit(d, p)
            res = evaluate_decoders(
                circuit, [MatchingDecoder(circuit, correlated=True), *neural], distance=d, p=p,
                max_shots=shots, max_errors=10**12, batch_size=EVAL_BATCH, seed=test_seed(d, p),
                reference="Correlated MWPM",
            )
            for r in res[1:]:
                both = r.errors - r.vs_ref_only_this
                ratio, lo, hi = paired_ratio_interval(r.vs_ref_only_this, r.vs_ref_only_ref, both)
                print(f"d={d} p={p:<7} {r.decoder:<4} shots={r.shots:>8}  LER/LER(corr MWPM) = {ratio:.3f} "
                      f"[{lo:.3f}, {hi:.3f}]  McNemar p = {r.vs_ref_p_value:.2g}", flush=True)
            results += res
    write_results_csv(OUT, results)


if __name__ == "__main__":
    main()
