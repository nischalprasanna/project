"""Figure 7: decoding with fluctuating defects, noise that no fixed matching graph can describe.

Shots come from ``defects.DefectMixture`` (DEFECT_PROB, DEFECT_STRENGTH in settings.py): in
each shot, with probability 0.5, one random qubit is 10x noisier for that shot only. Every
decoder below decodes the *same* held-out shots:

* "MWPM (nominal)": matching built from uniform noise, unaware of defects.
* "MWPM (calibrated)": edge weights re-estimated from CAL_SHOTS mixture shots (``calibration.py``).
  This learns the *average* noise, which is the best any fixed set of weights can do.
* "Corr. MWPM (avg. noise)": correlated matching built from the exact average noise
  (``DefectMixture.average_circuit``). The reference line. It is the strongest static matcher
  except at d = 3 for p <= 0.2%, where plain calibrated MWPM beats it (as in Figure 6).
* "MWPM (knows defect)" and "Corr. MWPM (knows defect)": oracles that are *told* which qubit was
  defective in each shot and use matching built for exactly that noise. Real hardware never
  tells you this. They show how much knowing the defect is worth to matching.
* "<net> (uniform-trained)": the network from Figures 3/4.
* "<net> (defect-trained)": the same network fine-tuned on mixture shots
  (``train_device_decoder.py --noise defect``). It is never told where the defect is. It has to
  work that out from the syndrome, if it can.

Run:     python experiments/fig7_defects.py --distance 3     (and --distance 5)
         python experiments/fig7_defects.py --plot           (re-plot from the CSVs)
Writes:  results/fig7_defects_d<d>.csv          one row per decoder per p (reference = Corr. MWPM (avg. noise))
         results/fig7_defects_d<d>_pairs.csv    every ordered pair of decoders, paired ratio + McNemar p
         results/fig7_defects_d<d>_split.csv    at p = 0.5%: LER on shots without vs with a defect
         results/fig7_defects.png
"""

import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np

from compare_common import NEURAL_KINDS, ratio_panel
from settings import (CAL_SHOTS, DEFECT_PROB, DEFECT_STRENGTH, EVAL_BATCH, MAX_ERRORS, MAX_SHOTS, P_SWEEP,
                      RESULTS, checkpoint_path, defect_calibration_seed, defect_checkpoint_path, defect_test_seed)

from neural_qec.calibration import calibrated_matching_decoder
from neural_qec.circuits import make_memory_circuit
from neural_qec.defects import NO_DEFECT, DefectAwareMatching, DefectMixture
from neural_qec.evaluate import evaluate_decoders, read_results_csv, write_results_csv
from neural_qec.matching import MatchingDecoder
from neural_qec.neural_decoder import NeuralDecoder, load_checkpoint
from neural_qec.plotting import errorbar_ler, log_axes, save, style_for
from neural_qec.sampling import sample_shots
from neural_qec.stats import mcnemar_p_value, paired_ratio_interval, wilson_interval

#: The better network at each distance (Figures 3 and 4).
NETWORK = {3: "mlp", 5: "cnn"}
REFERENCE = "Corr. MWPM (avg. noise)"
#: Physical error rate and number of shots for the defect / no-defect split.
SPLIT_P = 0.005
SPLIT_SHOTS = 1_000_000


def paths(distance: int):
    stem = f"fig7_defects_d{distance}"
    return RESULTS / f"{stem}.csv", RESULTS / f"{stem}_pairs.csv", RESULTS / f"{stem}_split.csv"


def build_decoders(distance: int, p: float, mixture: DefectMixture, networks: list) -> list:
    nominal = make_memory_circuit(distance, p)
    cal_det, _ = sample_shots(mixture, CAL_SHOTS, seed=defect_calibration_seed(distance, p))
    return [
        MatchingDecoder(nominal, name="MWPM (nominal)"),
        calibrated_matching_decoder(nominal, cal_det),
        MatchingDecoder(mixture.average_circuit(), correlated=True, name=REFERENCE),
        DefectAwareMatching(mixture),
        DefectAwareMatching(mixture, correlated=True),
        *networks,
    ]


def run(distance: int) -> None:
    main_csv, pairs_csv, split_csv = paths(distance)
    kind = NETWORK[distance]
    label = NEURAL_KINDS[kind]
    uniform_model, _ = load_checkpoint(checkpoint_path(kind, distance))
    defect_model, _ = load_checkpoint(defect_checkpoint_path(kind, distance))
    networks = [NeuralDecoder(uniform_model, f"{label} (uniform-trained)"),
                NeuralDecoder(defect_model, f"{label} (defect-trained)")]

    results, pair_rows, split_rows = [], [], []
    for p in P_SWEEP:
        mixture = DefectMixture(distance, p, DEFECT_PROB, DEFECT_STRENGTH)
        decoders = build_decoders(distance, p, mixture, networks)
        pairs = {}
        res = evaluate_decoders(
            mixture, decoders, distance=distance, p=p, max_shots=MAX_SHOTS[distance], max_errors=MAX_ERRORS,
            batch_size=EVAL_BATCH, seed=defect_test_seed(distance, p), reference=REFERENCE, pairs=pairs,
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

        if p == SPLIT_P:
            # Where do the errors happen? Decode fresh shots and split by whether the shot had a defect.
            sampler = mixture.compile_detector_sampler(seed=defect_test_seed(distance, p) + 7)
            failed = {dec.name: [] for dec in decoders}
            keys = []
            for _ in range(SPLIT_SHOTS // EVAL_BATCH):
                det, obs = sampler.sample(EVAL_BATCH)
                keys.append(sampler.last_keys)
                for dec in decoders:
                    failed[dec.name].append(np.any(dec.decode(det) != obs, axis=1))
            keys = np.concatenate(keys)
            for name, f in failed.items():
                f = np.concatenate(f)
                for group, mask in (("no defect", keys == NO_DEFECT), ("defect", keys != NO_DEFECT)):
                    n, k = int(mask.sum()), int(f[mask].sum())
                    lo, hi = wilson_interval(k, n)
                    split_rows.append(dict(distance=distance, p=p, decoder=name, group=group, shots=n, errors=k,
                                           ler=k / n, ci_low=lo, ci_high=hi))
                    print(f"  split d={distance} p={p} {name:<26} {group:<9} LER={k / n:.3e}", flush=True)

    write_results_csv(main_csv, results)
    for path, rows in ((pairs_csv, pair_rows), (split_csv, split_rows)):
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"wrote {main_csv}, {pairs_csv}, {split_csv}")


def draw_split(ax, split_csv, distance: int) -> None:
    with open(split_csv) as f:
        rows = list(csv.DictReader(f))
    names = list(dict.fromkeys(r["decoder"] for r in rows))
    x = np.arange(len(names))
    for offset, group, alpha in ((-0.2, "no defect", 0.45), (0.2, "defect", 1.0)):
        sel = [next(r for r in rows if r["decoder"] == n and r["group"] == group) for n in names]
        ler = np.array([float(r["ler"]) for r in sel])
        err = [ler - np.array([float(r["ci_low"]) for r in sel]), np.array([float(r["ci_high"]) for r in sel]) - ler]
        ax.bar(x + offset, ler, width=0.4, yerr=err, capsize=2, alpha=alpha,
               color=[style_for(n)["color"] for n in names], edgecolor="black", linewidth=0.5,
               label=f"shots {'with' if group == 'defect' else 'without'} a defect")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Logical error rate per shot")
    ax.set_title(f"d = {distance}, p = {SPLIT_P:.1%}: where the errors happen")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)


def plot() -> None:
    distances = [d for d in (3, 5) if paths(d)[0].exists()]
    if not distances:
        raise SystemExit("no fig7 CSVs yet: run with --distance 3 and/or --distance 5 first")
    fig, axes = plt.subplots(len(distances), 3, figsize=(19, 5.6 * len(distances)), squeeze=False)
    for row, d in enumerate(distances):
        main_csv, _, split_csv = paths(d)
        rows = read_results_csv(main_csv)
        names = list(dict.fromkeys(r["decoder"] for r in rows))
        ax = axes[row, 0]
        for name in names:
            errorbar_ler(ax, [r for r in rows if r["decoder"] == name], name, **style_for(name))
        log_axes(ax)
        ax.set_title(f"d = {d}: logical error rate with fluctuating defects (95% Wilson)")
        ax.legend(fontsize=8)
        ratio_panel(axes[row, 1], rows, names, reference=REFERENCE)
        axes[row, 1].set_title(f"d = {d}: relative to Corr. MWPM with average noise (paired 95% CI)", fontsize=10)
        axes[row, 1].legend(fontsize=8)
        draw_split(axes[row, 2], split_csv, d)
    fig.suptitle(f"Fluctuating defects: in each shot, with probability {DEFECT_PROB}, one random qubit is "
                 f"{DEFECT_STRENGTH:g}x noisier", y=1.0)
    save(fig, RESULTS / "fig7_defects.png")
    print(f"wrote {RESULTS / 'fig7_defects.png'}")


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
