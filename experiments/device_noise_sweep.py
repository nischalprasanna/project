"""Supporting table: how much does a miscalibrated noise model cost matching?

For each spread ``sigma`` of per-qubit error rates (0 = uniform), build the device
(``noise.sample_device``), sample held-out shots from it at p = 0.5%, and decode
them with matching built from three different noise models:

* "MWPM (nominal)": the uniform model. This is what you get if you never recalibrate.
* "MWPM (calibrated)": edge weights estimated from CAL_SHOTS device shots (``calibration.py``).
* "MWPM (true noise)": the exact device model. Real hardware never gives you this.

plus correlated matching with the nominal and the true model. No neural networks
here, so this runs in a few minutes and covers several devices (seeds) per sigma, to
show that the main experiment's device (seed DEVICE_SEED) is not a lucky draw.

Run:     python experiments/device_noise_sweep.py
Writes:  results/device_noise_sweep.csv
"""

import csv

from settings import CAL_SHOTS, DEVICE_SEED, RESULTS, calibration_seed, device_test_seed

from neural_qec.calibration import calibrated_matching_decoder
from neural_qec.circuits import make_memory_circuit
from neural_qec.evaluate import evaluate_decoders
from neural_qec.matching import MatchingDecoder
from neural_qec.noise import device_circuit, sample_device
from neural_qec.sampling import sample_shots
from neural_qec.stats import paired_ratio_interval

P = 0.005
SIGMAS = [0.0, 0.25, 0.5, 0.75, 1.0]
SEEDS = [DEVICE_SEED, DEVICE_SEED + 1, DEVICE_SEED + 2]
SHOTS = {3: 1_000_000, 5: 1_000_000}
REF = "MWPM (true noise)"
OUT = RESULTS / "device_noise_sweep.csv"


def main() -> None:
    rows = []
    for d in (3, 5):
        nominal = make_memory_circuit(d, P)
        for sigma in SIGMAS:
            for seed in SEEDS if sigma > 0 else SEEDS[:1]:
                device = sample_device(d, sigma, seed)
                true = device_circuit(d, P, device)
                cal_det, _ = sample_shots(true, CAL_SHOTS, seed=calibration_seed(d, P) + 100 * seed)
                decoders = [
                    MatchingDecoder(nominal, name="MWPM (nominal)"),
                    calibrated_matching_decoder(nominal, cal_det),
                    MatchingDecoder(true, name=REF),
                    MatchingDecoder(nominal, correlated=True, name="Corr. MWPM (nominal)"),
                    MatchingDecoder(true, correlated=True, name="Corr. MWPM (true noise)"),
                ]
                res = evaluate_decoders(
                    true, decoders, distance=d, p=P, max_shots=SHOTS[d], max_errors=10**9,
                    batch_size=200_000, seed=device_test_seed(d, P) + 100 * seed, reference=REF,
                )
                for r in res:
                    both = r.errors - r.vs_ref_only_this
                    ratio, lo, hi = paired_ratio_interval(r.vs_ref_only_this, r.vs_ref_only_ref, both)
                    rows.append(dict(distance=d, p=P, sigma=sigma, device_seed=seed, decoder=r.decoder,
                                     shots=r.shots, errors=r.errors, ler=r.ler, ci_low=r.ci_low, ci_high=r.ci_high,
                                     ratio_vs_true_mwpm=ratio, ratio_lo=lo, ratio_hi=hi,
                                     mcnemar_p=r.vs_ref_p_value))
                    print(f"d={d} sigma={sigma:<4} seed={seed} {r.decoder:<24} LER={r.ler:.4e}  "
                          f"vs true MWPM {ratio:.3f} [{lo:.3f}, {hi:.3f}]  p={r.vs_ref_p_value:.2g}", flush=True)
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
