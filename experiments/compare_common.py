"""Shared code for fig3 (d=3) and fig4 (d=5): neural decoders vs matching on the same test shots."""

import matplotlib.pyplot as plt

from settings import EVAL_BATCH, MAX_ERRORS, MAX_SHOTS, P_SWEEP, RESULTS, checkpoint_path, test_seed

from neural_qec.circuits import make_memory_circuit
from neural_qec.evaluate import evaluate_decoders, read_results_csv, write_results_csv
from neural_qec.matching import MatchingDecoder
from neural_qec.neural_decoder import NeuralDecoder, load_checkpoint
from neural_qec.plotting import errorbar_ler, log_axes, save, style_for
from neural_qec.stats import paired_ratio_interval

NEURAL_KINDS = {"mlp": "MLP", "cnn": "CNN"}


def load_neural_decoders(distance: int) -> list[NeuralDecoder]:
    """Load every trained checkpoint for this distance (skips models that were not trained)."""
    out = []
    for kind, label in NEURAL_KINDS.items():
        path = checkpoint_path(kind, distance)
        if path.exists():
            model, _ = load_checkpoint(path)
            out.append(NeuralDecoder(model, label))
        else:
            print(f"(no checkpoint at {path}, skipping {label})")
    return out


def run_comparison(distance: int, csv_path) -> None:
    neural = load_neural_decoders(distance)
    results = []
    for p in P_SWEEP:
        circuit = make_memory_circuit(distance, p)
        decoders = [MatchingDecoder(circuit), MatchingDecoder(circuit, correlated=True), *neural]
        res = evaluate_decoders(
            circuit, decoders, distance=distance, p=p, max_shots=MAX_SHOTS[distance],
            max_errors=MAX_ERRORS, batch_size=EVAL_BATCH, seed=test_seed(distance, p), reference="MWPM",
        )
        for r in res:
            print(f"d={distance} p={p:<7} {r.decoder:<16} shots={r.shots:>9} errors={r.errors:>6} "
                  f"LER={r.ler:.3e} [{r.ci_low:.2e}, {r.ci_high:.2e}]  {r.us_per_shot:7.2f} us/shot  "
                  f"vs MWPM: only-this={r.vs_ref_only_this} only-MWPM={r.vs_ref_only_ref} "
                  f"p={r.vs_ref_p_value:.2g}", flush=True)
        results += res
    write_results_csv(csv_path, results)


def plot_comparison(distance: int, csv_path, png_path) -> None:
    rows = read_results_csv(csv_path)
    names = list(dict.fromkeys(r["decoder"] for r in rows))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: absolute logical error rates.
    for name in names:
        errorbar_ler(ax1, [r for r in rows if r["decoder"] == name], name, **style_for(name))
    log_axes(ax1)
    ax1.set_title(f"d = {distance}: logical error rate (95% Wilson intervals)")
    ax1.legend()

    # Right: ratio to MWPM on the same shots, with paired intervals.
    ratio_panel(ax2, rows, names, reference="MWPM")
    ax2.set_title(f"d = {distance}: relative to MWPM on the same shots (paired 95% CI)")
    save(fig, png_path)


def ratio_panel(ax, rows: list[dict], names: list[str], reference: str) -> None:
    """Plot each decoder's LER divided by ``reference``'s, on the same shots, with paired 95% intervals.

    ``rows`` must come from a CSV whose ``vs_ref_*`` columns were computed against ``reference``.
    """
    for name in names:
        if name == reference:
            continue
        sel = sorted((r for r in rows if r["decoder"] == name), key=lambda r: r["p"])
        ps, ratios, lows, highs = [], [], [], []
        for r in sel:
            ref = next(x for x in rows if x["decoder"] == reference and x["p"] == r["p"])
            both = r["errors"] - r["vs_ref_only_this"]
            ratio, lo, hi = paired_ratio_interval(r["vs_ref_only_this"], r["vs_ref_only_ref"], both)
            assert both + r["vs_ref_only_ref"] == ref["errors"]  # bookkeeping check
            ps.append(r["p"]); ratios.append(ratio); lows.append(ratio - lo); highs.append(hi - ratio)
        ax.errorbar(ps, ratios, yerr=[lows, highs], label=name, capsize=3, markersize=5, **style_for(name))
    ax.axhline(1.0, color="black", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("Physical error rate p")
    ax.set_ylabel(f"LER / LER({reference})   (below 1 = better)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()


def results_paths(name: str):
    return RESULTS / f"{name}.csv", RESULTS / f"{name}.png"
