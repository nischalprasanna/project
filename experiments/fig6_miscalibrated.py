"""Figure 6: decoding a miscalibrated device (uneven per-qubit error rates).

The device (``noise.sample_device`` with DEVICE_SIGMA and DEVICE_SEED from settings.py)
has the same average error rate p as the uniform model, spread unevenly over its qubits.
Every decoder below decodes the *same* held-out device shots:

* "MWPM (nominal)" and "Corr. MWPM (nominal)": matching built from the uniform model,
  i.e. never recalibrated. This is what an out-of-date noise model gives you.
* "MWPM (calibrated)": matching whose edge weights were re-estimated from CAL_SHOTS device
  shots at the same p with the p_ij method (``calibration.py``). It sees only detection
  events, like real hardware would provide.
* "MWPM (true noise)" and "Corr. MWPM (true noise)": matching built from the exact device
  model. Real hardware never gives you this, so it is an upper bound on recalibration.
  The correlated one is the reference line in the right-hand panel.
* "<net> (uniform-trained)": the network from Figures 3/4, trained only on uniform noise.
* "<net> (device-trained)": the same network fine-tuned on device shots
  (``train_device_decoder.py``). We use the better network at each distance (MLP at d = 3,
  CNN at d = 5).

Run:     python experiments/fig6_miscalibrated.py --distance 3     (and --distance 5)
         python experiments/fig6_miscalibrated.py --plot           (re-plot from the CSVs)
Writes:  results/fig6_miscalibrated_d<d>.csv         one row per decoder per p (reference = Corr. MWPM (true noise))
         results/fig6_miscalibrated_d<d>_pairs.csv   every ordered pair of decoders, paired ratio + McNemar p
         results/device_noise_map_d<d>.csv           the device: multiplier per qubit
         results/fig6_miscalibrated.png
"""

import argparse
import csv

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

from compare_common import NEURAL_KINDS, ratio_panel
from settings import (CAL_SHOTS, DEVICE_SEED, DEVICE_SIGMA, EVAL_BATCH, MAX_ERRORS, MAX_SHOTS, P_SWEEP,
                      RESULTS, calibration_seed, checkpoint_path, device_checkpoint_path, device_test_seed)

from neural_qec.calibration import calibrated_matching_decoder
from neural_qec.circuits import make_memory_circuit
from neural_qec.evaluate import evaluate_decoders, read_results_csv, write_results_csv
from neural_qec.matching import MatchingDecoder
from neural_qec.neural_decoder import NeuralDecoder, load_checkpoint
from neural_qec.noise import device_circuit, sample_device
from neural_qec.plotting import errorbar_ler, log_axes, save, style_for
from neural_qec.sampling import sample_shots
from neural_qec.stats import mcnemar_p_value, paired_ratio_interval

#: The better network at each distance (Figures 3 and 4).
NETWORK = {3: "mlp", 5: "cnn"}
REFERENCE = "Corr. MWPM (true noise)"


def paths(distance: int):
    stem = RESULTS / f"fig6_miscalibrated_d{distance}"
    return stem.with_suffix(".csv"), RESULTS / f"{stem.name}_pairs.csv", RESULTS / f"device_noise_map_d{distance}.csv"


def write_device_map(distance: int, path) -> None:
    device = sample_device(distance, DEVICE_SIGMA, DEVICE_SEED)
    coords = make_memory_circuit(distance, 0.0).get_final_qubit_coordinates()
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["qubit", "x", "y", "role", "multiplier"])
        for q, (x, y) in sorted(coords.items()):
            role = "data" if int(x) % 2 == 1 else "measure"
            writer.writerow([q, x, y, role, device.multipliers[q]])


def run(distance: int) -> None:
    main_csv, pairs_csv, map_csv = paths(distance)
    write_device_map(distance, map_csv)
    device = sample_device(distance, DEVICE_SIGMA, DEVICE_SEED)
    kind = NETWORK[distance]
    label = NEURAL_KINDS[kind]
    uniform_model, _ = load_checkpoint(checkpoint_path(kind, distance))
    device_model, _ = load_checkpoint(device_checkpoint_path(kind, distance))
    networks = [NeuralDecoder(uniform_model, f"{label} (uniform-trained)"),
                NeuralDecoder(device_model, f"{label} (device-trained)")]

    results, pair_rows = [], []
    for p in P_SWEEP:
        nominal = make_memory_circuit(distance, p)
        true = device_circuit(distance, p, device)
        cal_det, _ = sample_shots(true, CAL_SHOTS, seed=calibration_seed(distance, p))
        decoders = [
            MatchingDecoder(nominal, name="MWPM (nominal)"),
            MatchingDecoder(nominal, correlated=True, name="Corr. MWPM (nominal)"),
            calibrated_matching_decoder(nominal, cal_det),
            MatchingDecoder(true, name="MWPM (true noise)"),
            MatchingDecoder(true, correlated=True, name=REFERENCE),
            *networks,
        ]
        pairs = {}
        res = evaluate_decoders(
            true, decoders, distance=distance, p=p, max_shots=MAX_SHOTS[distance], max_errors=MAX_ERRORS,
            batch_size=EVAL_BATCH, seed=device_test_seed(distance, p), reference=REFERENCE, pairs=pairs,
        )
        errors = {r.decoder: r.errors for r in res}
        for r in res:
            print(f"d={distance} p={p:<7} {r.decoder:<26} shots={r.shots:>9} errors={r.errors:>6} "
                  f"LER={r.ler:.3e} [{r.ci_low:.2e}, {r.ci_high:.2e}]  vs ref p={r.vs_ref_p_value:.2g}", flush=True)
        for (a, b), (only_a, only_b) in pairs.items():
            ratio, lo, hi = paired_ratio_interval(only_a, only_b, errors[a] - only_a)
            pair_rows.append(dict(distance=distance, p=p, decoder=a, reference=b, shots=res[0].shots,
                                  errors=errors[a], ref_errors=errors[b], only_this=only_a, only_ref=only_b,
                                  ratio=ratio, ratio_lo=lo, ratio_hi=hi, mcnemar_p=mcnemar_p_value(only_a, only_b)))
        results += res

    write_results_csv(main_csv, results)
    with open(pairs_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(pair_rows[0]))
        writer.writeheader()
        writer.writerows(pair_rows)
    print(f"wrote {main_csv}, {pairs_csv}, {map_csv}")


def draw_device(ax, distance: int, map_csv) -> None:
    with open(map_csv) as f:
        qubits = list(csv.DictReader(f))
    m = [float(q["multiplier"]) for q in qubits]
    norm = TwoSlopeNorm(vcenter=1.0, vmin=min(min(m), 0.99), vmax=max(max(m), 1.01))
    for role, marker in (("data", "o"), ("measure", "s")):
        sel = [q for q in qubits if q["role"] == role]
        sc = ax.scatter([float(q["x"]) for q in sel], [float(q["y"]) for q in sel],
                        c=[float(q["multiplier"]) for q in sel], cmap="coolwarm", norm=norm,
                        marker=marker, s=420 if distance == 3 else 200, edgecolors="black", linewidths=0.6)
    for q in qubits:
        ax.annotate(f"{float(q['multiplier']):.1f}", (float(q["x"]), float(q["y"])), ha="center", va="center",
                    fontsize=7 if distance == 3 else 5.5)
    ax.figure.colorbar(sc, ax=ax, label="error-rate multiplier (mean 1)", shrink=0.85)
    ax.set_aspect("equal")
    ax.invert_yaxis()  # Stim's convention: y grows downward
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"d = {distance} device: sigma = {DEVICE_SIGMA}, seed = {DEVICE_SEED}")
    ax.legend(handles=[Line2D([], [], marker="o", color="w", markeredgecolor="black", markersize=9, label="data qubit"),
                       Line2D([], [], marker="s", color="w", markeredgecolor="black", markersize=9, label="measure qubit")],
              loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=8)


def plot() -> None:
    distances = [d for d in (3, 5) if paths(d)[0].exists()]
    if not distances:
        raise SystemExit("no fig6 CSVs yet: run with --distance 3 and/or --distance 5 first")
    fig, axes = plt.subplots(len(distances), 3, figsize=(19, 5.4 * len(distances)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[0.9, 1, 1]))
    for row, d in enumerate(distances):
        main_csv, _, map_csv = paths(d)
        rows = read_results_csv(main_csv)
        names = list(dict.fromkeys(r["decoder"] for r in rows))
        draw_device(axes[row, 0], d, map_csv)
        ax = axes[row, 1]
        for name in names:
            errorbar_ler(ax, [r for r in rows if r["decoder"] == name], name, **style_for(name))
        log_axes(ax)
        ax.set_title(f"d = {d}: logical error rate on device shots (95% Wilson)")
        ax.legend(fontsize=8)
        ratio_panel(axes[row, 2], rows, names, reference=REFERENCE)
        axes[row, 2].set_title(f"d = {d}: relative to correlated MWPM told the true noise (paired 95% CI)", fontsize=10)
        axes[row, 2].legend(fontsize=8)
    save(fig, RESULTS / "fig6_miscalibrated.png")
    print(f"wrote {RESULTS / 'fig6_miscalibrated.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--distance", type=int, choices=[3, 5])
    parser.add_argument("--plot", action="store_true", help="only re-plot from the CSVs")
    args = parser.parse_args()
    if not args.plot:
        if args.distance is None:
            parser.error("give --distance 3 or 5 (or --plot)")
        run(args.distance)
    plot()


if __name__ == "__main__":
    main()
