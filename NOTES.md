# Project notes: decisions, dead ends, things to check

A running log written while building the project. Newest sections are at the bottom
of each list. "CHECK" marks things worth verifying yourself before you rely on them
(in an interview, a write-up, or a rewrite).

## Environment (2026-12-18)

- Machine: 4 CPU cores, 15 GB RAM, **no GPU**. All training runs are sized for that.
- Latest versions on PyPI when the project started, all used here: stim 1.16.0,
  pymatching 2.4.0, torch 2.16.0, numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2,
  pytest 9.2.0. They are pinned in `requirements.txt`.
- `download.pytorch.org` (the CPU-only wheel index) was blocked by this environment's
  network policy, so torch came from PyPI. On Linux that is the CUDA build
  (`2.16.0+cu132`, a big download), but it runs fine on CPU. On your laptop
  `pip install torch` gives you the right build for your machine.

## Design decisions

1. **Z-basis memory only** (`surface_code:rotated_memory_z`). The X-basis experiment
   is the same circuit with X and Z swapped, so its decoding problem has the same
   structure. Papers often report both, or their average. CHECK: if you want to claim
   "logical error rate" in general, run X memory too (one-line change in
   `circuits.CODE_TASK`).
2. **rounds = d.** This is the standard convention: you need about `d` rounds before
   measurement errors become as "expensive" to fake a logical error as data errors.
3. **Noise model** = Stim's generated-circuit parameters all set to `p`
   (`after_clifford_depolarization`, `before_round_data_depolarization`,
   `before_measure_flip_probability`, `after_reset_flip_probability`). It is uniform and
   circuit-level, and close to what papers call "SD6"-style noise. There is no idle noise
   during measurement. See the docstring of `circuits.make_memory_circuit`.
   CHECK: published thresholds differ by noise model, so compare our numbers only with
   papers that use the same one.
4. **Fresh samples instead of a fixed dataset** for training (`sampling.ShotStream`).
   Stim makes about 1M d=5 shots in 1.4 s on this machine, faster than the network
   trains, so there is no reason to store data. Side effect: no train-set overfitting.
5. **Three disjoint seed ranges**: training (1, 2, ...), validation for checkpoint
   selection (10 000), test shots for figures (>= 1 000 000, `settings.test_seed`).
6. **Same shots for every decoder** in the evaluation loop, plus a **paired** comparison
   (McNemar test, paired ratio interval) instead of eyeballing overlapping error bars.
   See `stats.py`.
7. **Adaptive stopping**: sample until every decoder has >= 300 errors, or a shot cap
   (20M at d=3, 10M at d=5/7). Because the loop decodes 200k shots per batch, every point
   gets at least 200k shots. CHECK: stopping on an error count makes the estimate
   very slightly biased (the same caveat applies to `sinter`). With 300+ errors it is
   negligible next to the error bars.
8. **Added correlated matching as a second baseline.** PyMatching 2.4 supports
   `enable_correlations=True`. It is a stronger baseline than plain MWPM, and
   leaving it out would make the neural decoder look better than it is. The
   original plan only asked for MWPM, so MWPM stays the main reference (ratios are
   relative to MWPM) and correlated MWPM is reported alongside it.
9. **CNN is 2D over the lattice with time slices as channels**, not a 3D CNN.
   Benchmark (batch 1024, 64 channels, 4 conv layers, one AdamW step, 4 threads):

   | distance | 2D CNN   | 3D CNN   | 3D / 2D |
   |----------|----------|----------|---------|
   | 3        | 46 ms    | 203 ms   | 4.4x    |
   | 5        | 310 ms   | 921 ms   | 3.0x    |

   Even the 2D CNN at 64 channels was too slow for d=5 on CPU (310 ms/step means
   20k steps take about 1.7 h), so the d=5 CNN uses 48 channels.
10. **Training mixture** p in {0.2%, 0.3%, 0.5%, 0.7%, 1%}, with validation at p = 0.5%.
    The network is *not* told p. Matching *is* told the exact p through the DEM weights.
    That is a deliberate handicap for the network, mentioned in the README.

## Findings along the way

- **Correlated matching does not correct every single fault.** Feeding each DEM error
  mechanism to the decoder one at a time (`tests/test_matching.py`): plain MWPM corrects
  all of them at d=3 and d=5, as a distance-3+ code should. Correlated MWPM fails on 6
  of 286 mechanisms at d=3, p=0.1% (1 at p=0.5%, 0 at p=1%), all of them rare
  "hyperedge" errors that Stim decomposed into several graphlike pieces (e.g. a fault
  that fires D5, D9, D12, D16). On random shots correlated MWPM is still better overall,
  because those faults are rare and the reweighting helps on common multi-error
  patterns. CHECK: I have not dug into PyMatching's correlated-matching algorithm to
  explain exactly why. Worth reading the PyMatching docs and changelog.
- **Quick MLP sanity run** (d=3, 4k steps x 1024 shots, 18 s): validation LER 1.59% vs
  MWPM 1.70% vs correlated MWPM 1.65% at p=0.5%. So even a small MLP beats matching at
  d=3, which matches the literature: at d=3 the decoding problem is small enough for an
  MLP to approximate the optimal (maximum-likelihood) decoder, and matching is not
  optimal under circuit-level noise.

- **Figure 1 sanity checks passed.** Low-p slopes (0.1% to 0.2%) of MWPM are 1.84, 2.96
  and 3.99 for d = 3, 5, 7, close to the expected (d + 1) / 2 = 2, 3, 4. Pairwise
  curve crossings (log-interpolated) for MWPM: d3/d5 at 0.64%, d5/d7 at 0.77%,
  d3/d7 at 0.69%. For correlated MWPM: 0.76%, 0.89%, 0.83%. So the threshold sits
  around 0.7% for MWPM and a bit higher for correlated matching. The crossings drift
  upward with distance, which is normal for small codes. CHECK: a proper threshold
  estimate needs larger d and a finite-size scaling fit. Ours is a rough read-off.
- **Correlated MWPM is worse than plain MWPM at d=3 for low p** (1.25e-3 vs 0.84e-3 at
  p=0.1%), and better above about 0.4%. Its d=3 low-p slope is only 1.41 instead of
  about 2. That is the fingerprint of the single-fault failures above: a fault the
  decoder cannot correct contributes a term proportional to p, which wins at small p.
  At d=5 and d=7 correlated MWPM is better at every p, with up to 2x lower LER at d=7.

- **Training runs** (4-core CPU, validation = 200k shots at p = 0.5%, seed 10 000,
  same shots for every row). Matching on that validation set: d=3 MWPM 1.70%,
  correlated 1.65%; d=5 MWPM 1.37%, correlated 1.10%.

  | model | d | parameters | steps x batch (shots seen) | wall time | best val LER (step) |
  |-------|---|-----------:|----------------------------|----------:|---------------------|
  | MLP 256x3 | 3 | 138,241 | 30k x 2048 (61M) | 3.8 min | 1.469% (27k) |
  | CNN 32ch x4 | 3 | 95,009 | 20k x 1024 (20M) | 5.3 min | 1.499% (19k) |
  | MLP 512x4 | 5 | 850,433 | 40k x 2048 (82M) | 20.3 min | 1.327% (38k) |
  | CNN 48ch x5 | 5 | 529,089 | 60k x 1024 (61M) | 64.5 min | 1.072% (60k) |
  | CNN 48ch x5, first run (archived) | 5 | 529,089 | 20k x 1024 (20M) | 24.5 min | 1.409% (20k) |

  Validation numbers pick the checkpoint and are *not* the reported results. Figures 3
  and 4 use fresh test shots.
- **The d=5 MLP was still improving when its learning rate hit the floor** (1.40% at 30k
  steps, 1.33% at 38k), but slowly: its last 8M shots stay between 1.33% and 1.35%. More steps or a bigger batch would probably help. CHECK by
  re-running with `--steps 80000`, which takes about 40 min.
- **Figure 3 (d=3, test shots)**: MLP and CNN beat MWPM at all 8 values of p, with LER ratios
  0.79 to 0.89 (MLP) and 0.81 to 0.92 (CNN), McNemar p < 1e-10 everywhere. That includes p = 0.1% and
  0.15%, which are below the training mix, so the networks extrapolate downward fine at d=3.
- **First d=5 comparison, with the CNN trained for 20k steps (archived in
  `results/cnn_d5_20k_steps/`)**: both networks beat MWPM at p <= 0.2% (ratios 0.75 to 0.89),
  tie it at 0.3% to 0.5%, and lose at 0.7% and 1% (ratios up to 1.06 for the MLP and 1.08 for the CNN).
  Correlated MWPM beats both networks at every p >= 0.15%.
- **Decision: re-train the d=5 CNN for 60k steps** (3x the shots, 64.5 min). Reason:
  Figure 2 showed the CNN needing 2.3x to 3.4x fewer training shots than the MLP to reach
  the same validation LER (2.5%: 5.1M vs 12.3M shots, 1.5%: 14.3M vs 49.2M), and still improving
  when its budget ended, so the 20k-step result understated it. The 20k run's CSVs, log and
  checkpoint are kept in `results/cnn_d5_20k_steps/` so nothing is hidden. Figures 2 and 4
  were re-generated with the 60k-step model. The MLP was *not* re-trained, so the d=5 MLP
  vs CNN comparison is no longer budget-matched (82M vs 61M shots, 20 vs 64.5 min).
  The 60k run's best checkpoint is its last step (1.072%), so it was still edging down when
  the cosine schedule reached its floor. Long-run sample efficiency, CNN vs MLP (shots to
  reach the same validation LER): 2.4x at 2.5%, 3.0x at 2.0%, 3.3x at 1.6%, 3.2x at 1.5%
  (15.4M vs 49.2M) and 3.3x at 1.33%.
- **Final d=5 comparison (Figure 4, 60k-step CNN)**: the CNN beats MWPM at all 8 values of p
  (ratios 0.62 to 0.90, McNemar p < 1e-11). The MLP beats MWPM below p = 0.5% (0.79 to 0.95,
  marginal at 0.4%), ties it at 0.5% and 0.7%, and loses at 1% (1.06, p = 1e-18).
  Note: the MWPM and correlated-MWPM numbers in fig4 moved slightly between the two runs
  (for example 3.2M vs 3.8M shots at p = 0.1%). That is not a change in matching. Adaptive
  stopping waits until *every* decoder has 300 errors, so a better network means more shots
  for everyone, and the extra shots shift matching's estimate within its error bars.
- **Paired test against correlated MWPM** (`experiments/paired_vs_correlated.py`,
  `results/paired_vs_correlated.csv`). Fig3/fig4 only test against plain MWPM, so I re-drew the
  exact same test shots and used correlated MWPM as the reference.
  - d=3: both networks beat it at every p (ratios 0.53 to 0.94, all p < 1e-15).
  - d=5 CNN: 0.72 at 0.1% (p = 3e-11), 0.97 at 0.15% (0.52), 0.91 at 0.2% (0.03),
    1.04 / 1.02 / 1.02 at 0.3% / 0.4% / 0.5% (0.34 / 0.46 / 0.45), 1.02 at 0.7% (0.04),
    1.04 at 1% (2e-8). With 16 tests at d=5, a Bonferroni correction leaves only 0.1% (better)
    and 1% (worse) significant. **Honest summary: the d=5 CNN ties correlated matching.**
  - d=5 MLP: 0.91 at 0.1% (0.06), about 1.08 to 1.10 at 0.15% to 0.2% (not significant),
    and 1.22 to 1.26 from 0.3% up (p < 1e-7).
- **Figure 5 timing oddity**: the d=5 MLP's single-shot latency is *higher* with 1 thread
  (176 µs) than with 4 (62 µs), although for a batch of one I expected threads not to matter.
  The d=3 MLP behaves as expected (35 µs vs 40 µs). CHECK: probably a PyTorch/BLAS kernel-choice
  effect for a 120x512 matrix at batch size 1, but I have not confirmed it. Profile with
  `torch.profiler` if it matters.
- **Figure 5 used the 20k-step d=5 CNN checkpoint** (it was timed before the retrain). The 60k
  model has the same architecture and operation count, so I did not re-time it. CHECK by
  re-running `fig5_decode_time.py` on an idle machine if you want exact numbers.

## Dead ends and things that did not work

- Installing the CPU-only torch wheel from download.pytorch.org: blocked by the network
  policy (see Environment).
- A training smoke test with a tiny MLP (64 hidden units, 600 steps at p=1%) only got the
  logical error rate from 18.7% (no decoding) to 13.9%, which is far from matching.
  That is the first lesson: small networks plus little data at a *high* p learn slowly.
  The test now trains at p=0.5% for 1500 steps.

## Open questions / CHECK list

- [ ] CHECK the threshold estimate from Figure 1 against Stim's getting-started notebook,
      which uses the same noise model.
- [ ] CHECK whether the neural decoders' advantage holds at low p, where they saw fewer
      informative training examples (Figure 3/4 low-p end, wide error bars).
- [ ] CHECK decode-time numbers on your own machine. Absolute times depend heavily on
      hardware, and only the ratios are meaningful.
