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

### Miscalibrated-noise experiment (Figure 6, added after the main results)

11. **Device model = one log-normal error-rate multiplier per qubit** (`noise.py`), rescaled
    to mean 1 so the device's average error rate equals the nominal p. Two-qubit channels
    use the mean multiplier of the pair. Same gates, same detectors, so every decoder built
    for the uniform circuit runs unchanged on device shots. sigma = 0.5 is an assumption
    ("90% of qubits between 0.44x and 2.3x"), not a fit to any real chip.
12. **sigma = 0.5 and device seed 1 were fixed in `settings.py` before any result existed.**
    The sweep (`device_noise_sweep.py`) then showed that seed 1 is the *mildest* of three
    devices at d = 3 (miscalibration costs plain MWPM 0.7% there, vs 7% and 13% on seeds 2
    and 3). I kept it anyway, because picking the device after seeing results is
    cherry-picking, and report all three seeds in the sweep table instead.
13. **Recalibrated matching uses the p_ij method** (`calibration.py`): keep the nominal
    graph's edges and observable flags, replace every weight with a probability estimated
    from detector correlations in CAL_SHOTS = 2M device shots at the same p. Only plain
    MWPM is recalibrated. Correlated matching needs the probabilities of errors that flip
    3 or 4 detectors, which pair statistics do not give directly. CHECK: fitting per-qubit
    rates to the detector statistics and rebuilding the full DEM would give a recalibrated
    *correlated* matcher, the strongest fair baseline. Not done.
14. **"True noise" matching is a stand-in for the best possible recalibration, not a strict
    upper bound.** Recalibrated plain MWPM actually beats true-noise plain MWPM by 1–5% (see
    Findings), so "told the true noise" does not mean "best weights for matching".
15. **Networks are fine-tuned, not retrained** (`train_device_decoder.py`): start from the
    uniform-noise checkpoint, lr 3e-4 (vs 1e-3), 200 warm-up steps, 20M device shots. This is
    the pretrain-then-fine-tune recipe AlphaQubit used. Training from scratch on device
    shots was not tried. Only the better network per distance is fine-tuned (MLP at d = 3,
    CNN at d = 5).
16. **Reference line in Figure 6 = correlated MWPM told the true noise**, the strongest
    matcher at d = 5. At d = 3 correlated matching is weak at low p (Figure 1), so plain
    MWPM sits below that line there. Every pairwise comparison is in
    `results/fig6_miscalibrated_d<d>_pairs.csv`, so any other reference can be read off.
17. **Separate seed ranges** for calibration shots (2 000 000 + ...) and device test shots
    (3 000 000 + ...), disjoint from training (1, 2), validation (10 000) and the uniform
    test shots. Device fine-tuning uses training seed 2.

### Fluctuating-defect experiment (Figure 7, added after Figure 6)

18. **Why this experiment.** Figure 6 showed that static uneven noise still fits matching's model,
    so recalibration fixes it. The natural next test is noise that does *not* fit: per-shot
    fluctuations. `defects.py`: in each shot, with probability 0.5, one uniformly random qubit is
    10x noisier for the whole shot (all channels touching it). A simplified two-level-system (TLS)
    defect. Real TLS defects persist over many shots; redrawing every shot is the hardest case for
    any static decoder and the cleanest test of per-shot adaptation.
19. **prob = 0.5 and strength = 10 were committed (eea6d11) before any network was trained or
    evaluated on this noise.** The only thing run before that commit was a matching-only test
    that showed the oracle's gain at d = 3 is small (about 4%), plus a short pilot.
20. **Reference = correlated MWPM built from the exact *average* noise** (`average_circuit`), the
    best a static matcher can know. Recalibrated MWPM estimates the same average from data.
21. **Oracle decoders** ("knows defect") are told each shot's defect and decode with matching
    built for exactly that circuit. Implementation detail worth knowing: the mixture sampler keeps
    the per-shot keys of its last batch (`MixtureSampler.last_keys`), and the oracle reads them, so
    it only works when it decodes the batch that was just sampled. `evaluate_decoders` does exactly
    that, and the oracle raises an error otherwise.
22. **Same fine-tuning budget as Figure 6** (20M shots, lr 3e-4), decided before training. Seeds:
    recalibration shots 4 000 000 + ..., test shots 5 000 000 + ..., detectability probe 6 000 000 + ...
23. **Defect detectability probe** (`defect_detectability.py`): a separate MLP classifier with one
    output per class (no defect, or which qubit) trained on 8M (d = 3) / 16M (d = 5) mixture shots at
    p = 0.5%. It answers "is the information even in the syndrome?", which separates "the decoder
    failed to learn" from "nothing could be learned". It is a lower bound: a better classifier
    might find more.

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

### Miscalibrated-noise experiment (Figure 6)

- **Recalibrated matching beats matching told the true noise.** Even on *uniform* noise,
  p_ij-calibrated MWPM makes 1.3% (d = 3) and 2.2% (d = 5) fewer errors than MWPM built from the exact
  DEM (p = 0.5%, 1M shots, both McNemar p < 1e-10). On the repetition code, where every error flips at
  most two detectors, the estimates match the true probabilities within 2.6%. On the surface code, the
  estimated bulk-edge probabilities are up to 2x the DEM's and the boundary ones about 0.8x. My guess:
  Y errors flip 3–4 detectors, `decompose_errors` splits them into two independent-looking edges, and
  pair statistics put part of that correlation back into the weights. CHECK this. It is the kind of
  claim an expert will poke at.
- **Sweep, p = 0.5%, three devices per sigma** (`results/device_noise_sweep.csv`), ratio of each
  matcher's errors to MWPM told the true noise, min–max over devices:

  | sigma | d | MWPM (nominal) | MWPM (calibrated) | Corr. MWPM (nominal) | Corr. MWPM (true noise) |
  |------:|--:|---------------:|------------------:|---------------------:|------------------------:|
  | 0     | 3 | 1.000          | 0.987             | 0.963                | 0.963                   |
  | 0.5   | 3 | 1.007–1.129    | 0.964–0.990       | 0.988–1.123          | 0.972–1.008             |
  | 1.0   | 3 | 1.018–1.591    | 0.951–1.007       | 0.995–1.388          | 0.959–0.979             |
  | 0     | 5 | 1.000          | 0.978             | 0.777                | 0.777                   |
  | 0.5   | 5 | 1.041–1.089    | 0.962–0.982       | 0.814–0.820          | 0.716–0.774             |
  | 1.0   | 5 | 1.184–1.449    | 0.967–0.981       | 0.924–1.071          | 0.682–0.773             |

  The cost of a stale model depends a lot on *which* qubits are bad, not just on sigma: at d = 3,
  sigma = 0.5, the three devices lose 0.7%, 13% and 7%. The device LER itself also moves (MWPM told the
  true noise: 1.21% to 1.62% at the same average p), so "same average p" does not mean "same difficulty".
- **Fine-tuning runs** (validation = 200k *device* shots at p = 0.5%, seed 10 000):

  | model | d | fine-tuning | wall time | first val point | best val (step) |
  |-------|---|-------------|----------:|----------------:|-----------------|
  | MLP 256x3 | 3 | 10k x 2048 (20M), lr 3e-4 | 1.1 min | 1.359% (after 1M shots) | 1.334% (8k) |
  | CNN 48ch x5 | 5 | 20k x 1024 (20M), lr 3e-4 | 29.8 min | 1.114% (after 0.5M shots) | 1.056% (19k) |

  The d = 5 fine-tune ran at 89 s per 1000 steps, against 65 s for the uniform training. The device
  circuit is flattened (no REPEAT block, every noise channel written per qubit), and Stim samples it
  more slowly. The per-qubit noise is the same in every round, so the REPEAT block could be kept.
  CHECK: rewrite `device_circuit` to edit the loop body instead of flattening.
- **Figure 6, d = 3** (device seed 1, the mild one): a stale model costs plain MWPM at most 1.3%,
  correlated matching up to 17% (at p = 0.1%). Recalibrated MWPM beats true-noise MWPM by 3–7%. The
  uniform-trained MLP is within 2% of the fine-tuned one (significant only at p = 1%). The fine-tuned MLP
  beats recalibrated MWPM by 7–20% and correlated MWPM told the true noise by 8–45% (all p < 1e-9).
- **Figure 6, d = 5**: a stale model costs plain MWPM 4–10% and correlated matching 5–15%. Recalibrated
  MWPM is 0–3% better than true-noise MWPM. The uniform-trained CNN is 4–14% worse than the fine-tuned
  one (all p < 0.04). The fine-tuned CNN beats recalibrated MWPM by 6–37% (p < 1e-16) and nominal
  correlated matching at p <= 0.15% (0.80, 0.87), ties it above. Against correlated MWPM told the true
  noise: 0.92 / 0.92 / 0.98 / 1.00 / 1.04 for p = 0.1% to 0.4% (all p >= 0.09), then 1.05 at 0.5%, 0.7%,
  1% (p = 0.015, 1e-4, 8e-12). Under uniform noise the CNN was 0.72 at 0.1% and 1.04 at 1% against
  correlated matching, so the device made its relative position slightly worse, not better. One
  possible reason: the fine-tune saw 20M shots, against 61M for the original training. CHECK.

### Fluctuating-defect experiment (Figure 7)

- **Pilot (scratch runs, before fine-tuning; not saved).** At d = 5 the correlated oracle gained
  only single-digit percent over average-noise correlated matching, and the uniform-trained CNN
  was already roughly level with average-noise correlated matching at p = 0.5%. So the room for a
  defect-specific gain was always going to be small. The final runs confirm this (below).
- **Fine-tuning runs** (validation = 200k *mixture* shots at p = 0.5%, 20M training shots, lr 3e-4):

  | model | d | wall time | first val point | best val (step) |
  |-------|---|----------:|----------------:|-----------------|
  | MLP 256x3 | 3 | 1.5 min | 2.191% (after 1M shots) | 2.184% (6.5k) |
  | CNN 48ch x5 | 5 | 37.5 min | 1.471% (after 0.5M shots) | 1.406% (17.5k) |

  The MLP's validation curve is flat: it starts where it ends. The CNN improves by about 4%.
- **Figure 7, d = 3.** Recalibrated MWPM is 2–3% better than nominal (0.966–0.985). Correlated matching
  built from the average noise *loses* to plain calibrated MWPM for p <= 0.2% (1.12–1.28), as in
  Figures 1 and 6, so the reference line is not the strongest static matcher at that end. Correlated
  oracle vs average-noise correlated: 0.873–0.972, all significant (the weakest, p = 0.3%, at
  McNemar p = 0.028). MLP defect-trained vs uniform-trained: a tie at every p except 0.978 at p = 0.5%
  (p = 3e-6). The fine-tuned MLP beats every matcher at every p: 0.65–0.91 vs average-noise correlated,
  0.74–0.97 vs the correlated oracle (all p <= 0.0024).
- **Figure 7, d = 5.** Recalibrated vs nominal MWPM: 0.968–1.007 (significant only for p >= 0.4%).
  Correlated oracle vs average-noise correlated: 0.919–0.956, all significant (p <= 0.0072). CNN
  defect-trained vs uniform-trained: 0.949–0.990 (significant at 0.15%, 0.3%, 0.7%, 1%). CNN
  defect-trained vs average-noise correlated: 0.741 (p = 4e-9), 0.844, 0.859 at p = 0.1–0.2%; ties at
  0.3–0.7%; 1.024 at 1% (p = 4e-4). Vs the correlated oracle: 0.796 at 0.1% (p = 2e-5); 0.92 and 0.92 at
  0.15% and 0.2% (n.s.); ties at 0.3–0.4%; 1.054, 1.059, 1.072 at 0.5%, 0.7%, 1% (p = 0.003, 1e-7, 6e-24).
- **Defect penalty** (LER on defect shots / LER on clean shots, p = 0.5%, 1M shots, about 500k each):

  | decoder | d = 3 clean | d = 3 defect | penalty | d = 5 clean | d = 5 defect | penalty |
  |---------|------------:|-------------:|--------:|------------:|-------------:|--------:|
  | MWPM (nominal) | 1.731% | 3.383% | 1.95 | 1.413% | 2.116% | 1.50 |
  | MWPM (calibrated) | 1.692% | 3.279% | 1.94 | 1.379% | 2.079% | 1.51 |
  | Corr. MWPM (avg. noise) | 1.693% | 3.294% | 1.95 | 1.100% | 1.681% | 1.53 |
  | MWPM (knows defect) | 1.731% | 3.041% | 1.76 | 1.413% | 1.952% | 1.38 |
  | Corr. MWPM (knows defect) | 1.688% | 2.863% | 1.70 | 1.094% | 1.522% | 1.39 |
  | network, uniform-trained | 1.497% | 2.928% | 1.96 | 1.123% | 1.721% | 1.53 |
  | network, defect-trained | 1.501% | 2.899% | 1.93 | 1.105% | 1.693% | 1.53 |

  On clean shots the plain oracle *is* nominal MWPM (both use the uniform circuit), and the
  correlated oracle is within 0.5% of average-noise correlated matching. All of the oracles' gain is
  on defect shots. The d = 5 CNN's
  fine-tuning gain is the same on both kinds of shot (-1.7% clean, -1.6% defect), so it learned
  the slightly higher average noise, not the defect. At d = 3 the MLP's gain is all on defect shots
  (+0.3% clean, -1.0% defect), but it is tiny and I have no paired test for it.
- **Detectability probe** (`results/defect_detectability.csv`, p = 0.5%, 400k test shots):

  | d | qubits | train shots | AUC (defect?) | top-1 (which qubit) | top-1, most confident 10% | chance |
  |--:|-------:|------------:|--------------:|--------------------:|--------------------------:|-------:|
  | 3 | 17 | 8.2M | 0.604 | 21.4% | 40.3% | 5.9% |
  | 5 | 49 | 16.4M | 0.589 | 15.0% | 36.5% | 2.0% |

  Counting faults explains it: summing every noise channel's probability, the uniform circuit at
  p = 0.5% has about 1.0 (d = 3) and 4.8 (d = 5) expected faults per shot, and the 10x defect adds
  0.5 (0.36–0.85 depending on the qubit) and 0.9 (0.54–1.39). Often the defect does nothing at all
  in a given shot.
- **Conclusion.** Per-shot defects at this strength are almost invisible in one shot, so there is
  little to adapt to, and the networks did not. The experiment was still worth running: the oracle
  and the split show *how much* adaptation could be worth and that the networks got none of it.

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
- [x] Noise that matching cannot model even after recalibration: per-shot fluctuating defects.
      Done as Figure 7. Result: the defect is too faint in one shot for the networks to adapt.
- [ ] CHECK defects that *persist* for many shots (for example, the same qubit is bad for a block
      of 1000 shots, then a new one is drawn). Evidence then accumulates across shots. Compare a
      network that sees a running summary of recent syndromes with matching that re-weights edges from
      a sliding-window p_ij estimate. This is the version closest to real TLS defects and the most
      likely place for a learning decoder to win.
- [ ] CHECK a defect-strength sweep (3x, 10x, 30x, 100x) for the detectability probe. At some strength
      the defect must become visible in one shot. Where that happens tells you which real defects a
      per-shot decoder could handle.
- [ ] CHECK a stronger detectability probe (the CNN, more training shots). The MLP probe is a lower
      bound on what the syndrome reveals.
- [ ] CHECK longer defect fine-tuning, or training from scratch on mixture shots. The d = 5 CNN was
      still improving slowly at 20M shots.
- [ ] CHECK a recalibrated *correlated* matcher: fit per-qubit multipliers to the measured
      detector statistics, rebuild the full DEM, enable correlations. Figure 6 uses correlated
      matching told the true noise as a stand-in for it.
- [ ] CHECK fine-tuning the d = 5 CNN longer (20M shots so far), and training from scratch on
      device shots, to see whether the 5% gap to true-noise correlated matching at p >= 0.5% closes.
- [ ] CHECK the networks on device seeds 2 and 3 (only matching was run on them).

