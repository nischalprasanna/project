"""Shared plotting helpers so every figure uses the same colors, markers and error bars."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # render to files; no display needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

#: One fixed style per decoder, so a decoder looks the same in every figure.
STYLES = {
    "MWPM": dict(color="#1f77b4", marker="o"),
    "Correlated MWPM": dict(color="#17becf", marker="s"),
    "MLP": dict(color="#d62728", marker="^"),
    "CNN": dict(color="#ff7f0e", marker="D"),
    # Miscalibrated-noise experiment (fig6). Gray = matching that assumes uniform noise,
    # green = matching recalibrated from data, blue/cyan = matching told the true noise,
    # hollow dashed = network trained on uniform noise, solid = fine-tuned on the device.
    "MWPM (nominal)": dict(color="#7f7f7f", marker="o", linestyle="--"),
    "Corr. MWPM (nominal)": dict(color="#7f7f7f", marker="s", linestyle=":"),
    "MWPM (calibrated)": dict(color="#2ca02c", marker="P"),
    "MWPM (true noise)": dict(color="#1f77b4", marker="o"),
    "Corr. MWPM (true noise)": dict(color="#17becf", marker="s"),
    "MLP (uniform-trained)": dict(color="#d62728", marker="^", linestyle="--", markerfacecolor="none"),
    "MLP (device-trained)": dict(color="#d62728", marker="^"),
    "CNN (uniform-trained)": dict(color="#ff7f0e", marker="D", linestyle="--", markerfacecolor="none"),
    "CNN (device-trained)": dict(color="#ff7f0e", marker="D"),
    # Fluctuating-defect experiment (fig7). Cyan = best static matcher, purple = oracle matchers
    # that are told each shot's defect, solid network = fine-tuned on defect shots.
    "Corr. MWPM (avg. noise)": dict(color="#17becf", marker="s"),
    "MWPM (knows defect)": dict(color="#9467bd", marker="o", linestyle="-."),
    "Corr. MWPM (knows defect)": dict(color="#9467bd", marker="s"),
    "MLP (defect-trained)": dict(color="#d62728", marker="^"),
    "CNN (defect-trained)": dict(color="#ff7f0e", marker="D"),
}

#: Colors for distances in the threshold plot.
DISTANCE_COLORS = {3: "#2ca02c", 5: "#9467bd", 7: "#8c564b"}


def style_for(name: str) -> dict:
    return STYLES.get(name, dict(color="gray", marker="x"))


def errorbar_ler(ax, rows: list[dict], label: str, **style) -> None:
    """Plot logical error rate vs physical error rate with asymmetric Wilson error bars.

    ``rows`` are result dicts (see ``evaluate.read_results_csv``) for one decoder and distance.
    Points with zero observed errors are drawn as downward triangles at the
    upper end of their interval (an upper bound), since log axes cannot show 0.
    """
    rows = sorted(rows, key=lambda r: r["p"])
    p = np.array([r["p"] for r in rows])
    ler = np.array([r["ler"] for r in rows])
    lo = np.array([r["ci_low"] for r in rows])
    hi = np.array([r["ci_high"] for r in rows])
    seen = ler > 0
    ax.errorbar(
        p[seen], ler[seen], yerr=[ler[seen] - lo[seen], hi[seen] - ler[seen]],
        label=label, capsize=3, markersize=5, linewidth=1.3, **style,
    )
    if (~seen).any():
        ax.scatter(p[~seen], hi[~seen], marker="v", color=style.get("color", "gray"), zorder=3)


def log_axes(ax, xlabel="Physical error rate p", ylabel="Logical error rate per shot") -> None:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", alpha=0.3)


def save(fig, path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
