"""Figure 5: how long each decoder takes per shot.

Two numbers per decoder, because they answer different questions:

* **Throughput** (batched): decode 100k shots in one call, divide by 100k. This is
  what matters for offline simulation. Neural networks shine here because a big
  matrix multiply amortizes the Python and framework overhead.
* **Latency** (one shot at a time): what a real-time decoder on hardware would face.
  Each syndrome has to be decoded before the next ones pile up, roughly every
  microsecond on superconducting qubits. PyTorch's per-call overhead dominates here.

Neural decoders are timed with 1 CPU thread and with 4 threads. PyMatching always
uses 1 thread, so the 1-thread numbers are the apples-to-apples comparison.
Each measurement is repeated and we report mean and standard deviation. Absolute numbers
depend on this machine (see NOTES.md). The *ratios* are the meaningful part.

Run:     python experiments/fig5_decode_time.py           (measure + plot, about 5 min, idle machine!)
         python experiments/fig5_decode_time.py --plot    (re-plot from the CSV only)
Writes:  results/fig5_decode_time.csv and .png
"""

import csv
import platform
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch

from compare_common import load_neural_decoders
from settings import RESULTS

from neural_qec.circuits import make_memory_circuit
from neural_qec.matching import MatchingDecoder
from neural_qec.plotting import save, style_for
from neural_qec.sampling import sample_shots

CSV = RESULTS / "fig5_decode_time.csv"
PNG = RESULTS / "fig5_decode_time.png"
P = 0.005
BATCH_SHOTS = 100_000
LATENCY_SHOTS = 2_000
REPEATS = 5


def time_batched(decoder, det) -> list[float]:
    decoder.decode(det[:1000])  # warm-up
    out = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        decoder.decode(det)
        out.append(1e6 * (time.perf_counter() - start) / len(det))
    return out


def time_latency(decoder, det) -> list[float]:
    decoder.time_single_shot(det[:50])  # warm-up
    return [1e6 * decoder.time_single_shot(det) for _ in range(REPEATS)]


def run() -> None:
    rows = []
    for d in (3, 5):
        circuit = make_memory_circuit(d, P)
        det, _ = sample_shots(circuit, BATCH_SHOTS, seed=424242 + d)
        lat_det = det[:LATENCY_SHOTS]
        entries = [(dec, 1) for dec in (MatchingDecoder(circuit), MatchingDecoder(circuit, correlated=True))]
        entries += [(dec, t) for dec in load_neural_decoders(d) for t in (1, 4)]
        for dec, threads in entries:
            torch.set_num_threads(threads)
            for mode, fn, data in (("throughput", time_batched, det), ("latency", time_latency, lat_det)):
                vals = fn(dec, data)
                rows.append(dict(distance=d, decoder=dec.name, threads=threads, mode=mode,
                                 us_per_shot_mean=float(np.mean(vals)), us_per_shot_std=float(np.std(vals)),
                                 repeats=REPEATS, shots=len(data), p=P))
                print(f"d={d} {dec.name:<16} threads={threads} {mode:<10} "
                      f"{np.mean(vals):9.3f} +- {np.std(vals):.3f} us/shot", flush=True)
    torch.set_num_threads(4)

    machine = f"{platform.processor() or platform.machine()}, {torch.get_num_threads()} threads available"
    with open(CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) + ["machine"])
        writer.writeheader()
        writer.writerows([{**r, "machine": machine} for r in rows])


def plot() -> None:
    with open(CSV) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["distance"], r["threads"] = int(r["distance"]), int(r["threads"])
        r["us_per_shot_mean"], r["us_per_shot_std"] = float(r["us_per_shot_mean"]), float(r["us_per_shot_std"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, mode in zip(axes, ("throughput", "latency")):
        sel = [r for r in rows if r["mode"] == mode]
        labels = [f"{r['decoder']}\n{r['threads']} thr" for r in sel if r["distance"] == 3]
        x = np.arange(len(labels))
        for i, d in enumerate((3, 5)):
            rd = [r for r in sel if r["distance"] == d]
            colors = [style_for(r["decoder"])["color"] for r in rd]
            ax.bar(x + (i - 0.5) * 0.38, [r["us_per_shot_mean"] for r in rd], 0.38,
                   yerr=[r["us_per_shot_std"] for r in rd], capsize=3, color=colors,
                   alpha=0.55 if d == 3 else 1.0, edgecolor="black")
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_yscale("log")
        ax.set_ylabel("Microseconds per shot")
        title = "Batched throughput (100k shots per call)" if mode == "throughput" else "Single-shot latency"
        ax.set_title(f"{title}, p = {P}")
        ax.grid(True, axis="y", which="both", alpha=0.3)
        handles = [Patch(facecolor="gray", alpha=0.55, edgecolor="black", label="d = 3 (lighter)"),
                   Patch(facecolor="gray", edgecolor="black", label="d = 5 (darker)")]
        ax.legend(handles=handles, fontsize=8)
    save(fig, PNG)


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        run()
    plot()
