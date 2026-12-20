# Neural-network decoder for the surface code

Train neural networks (an MLP and a CNN) to decode the **rotated surface code** under
**circuit-level depolarizing noise**, and compare them honestly against
**minimum-weight perfect matching** (PyMatching), the standard decoder. Every shot is simulated
with **Stim**. Decoders are compared on the *same* held-out shots, with 95% confidence
intervals and paired significance tests.

> New to quantum error correction? Start with **[LEARNING.md](LEARNING.md)**. It walks
> from qubits and Pauli errors to how each plot here should be read, points to the exact
> code for each concept, and ends with interview questions.
> **[NOTES.md](NOTES.md)** logs every design decision, dead end and open question.

## Results at a glance

Logical error rate (LER) per shot (d rounds) at physical error rate p = 0.5%, on held-out test shots.
Brackets are 95% Wilson intervals. "vs MWPM" is the LER ratio on the same shots (below 1 = better).
Every number comes from `results/*.csv`. Regenerate the table with `python experiments/summarize_results.py`.

| d | decoder | LER at p = 0.5% | vs MWPM |
|---|---------|-----------------|---------|
| 3 | MWPM (PyMatching) | 1.75% [1.69, 1.81] | 1 |
| 3 | Correlated MWPM | 1.69% [1.63, 1.74] | 0.965 |
| 3 | **MLP** | **1.49% [1.43, 1.54]** | **0.849** |
| 3 | CNN | 1.53% [1.48, 1.58] | 0.874 |
| 5 | MWPM (PyMatching) | 1.36% [1.31, 1.41] | 1 |
| 5 | **Correlated MWPM** | **1.09% [1.04, 1.14]** | **0.802** |
| 5 | MLP | 1.33% [1.28, 1.38] | 0.976 |
| 5 | CNN | 1.11% [1.06, 1.15] | 0.814 |

At d = 5, p = 0.5%, the CNN and correlated MWPM are statistically tied (paired ratio CNN / correlated
1.015 [0.978, 1.054], McNemar p = 0.45, from `results/paired_vs_correlated.csv`).

**What this says**

- **At d = 3 the neural decoders win clearly.** Both beat matching at all 8 error rates from
  0.1% to 1%, by 11–21% (MLP) and 8–19% (CNN), with McNemar p < 1e-10 at every point. They
  also beat correlated matching. They generalize below the training range: p = 0.1% and 0.15% were
  never in the training mix.
- **At d = 5 the CNN beats plain matching everywhere and roughly ties correlated matching.**
  Against MWPM its ratio is 0.62 to 0.90 at all 8 error rates (McNemar p < 1e-11 everywhere). Against
  correlated MWPM, on the same shots, it is clearly better at p = 0.1% (ratio 0.72, p = 3e-11) and clearly
  worse at p = 1% (1.04, p = 2e-8). In between, the ratio runs from 0.91 to 1.04 and the differences
  are either not significant (0.15%, 0.3% to 0.5%) or only marginal (0.2%: better, p = 0.03; 0.7%:
  worse, p = 0.04). With 16 tests in that table, treat those two marginal results as ties.
- **The d = 5 MLP is the weak one.** It beats plain MWPM only below 0.5% (ratio 0.79 to 0.95, the last one
  marginal at p = 0.04), ties it at 0.5% to 0.7%, and loses at 1% (1.06, p = 1e-18). It is 22% to 26% worse than correlated matching
  from 0.3% up.
- **Training budget decided the d = 5 result.** The same CNN trained for 20k instead of 60k steps lost
  to plain MWPM at 0.7% and 1%. That run is archived in `results/cnn_d5_20k_steps/` (see NOTES.md).
- **Matching is far faster.** At d = 5, PyMatching decodes a shot in 2.2 µs (batched) on one CPU
  thread. The MLP takes 16 µs and the CNN 112 µs on one thread. Single-shot latency is worse
  still for the networks (Figure 5). These networks are not real-time decoders.

### A miscalibrated device (Figure 6)

Real chips do not have one error rate. Each qubit has its own, and a decoder's noise model goes
stale as those rates drift. `src/neural_qec/noise.py` simulates such a device: every qubit gets
its own error-rate multiplier (log-normal, sigma = 0.5, mean 1, so the *average* p is unchanged).
Every decoder then decodes the same held-out device shots:

- matching that still assumes uniform noise ("nominal"),
- matching **recalibrated from 2M device shots** using only detection events (the p_ij
  method, `src/neural_qec/calibration.py`), which is what you can do on real hardware,
- matching told the exact device noise, which real hardware never gives you,
- the uniform-trained networks, and the same networks **fine-tuned on 20M device shots**.

**What it says**

- **A stale noise model costs matching 4–10% at d = 5** on this device (plain MWPM; 5–15% for
  correlated matching). At d = 3 this device is mild for plain MWPM (at most 1.3%) but not for
  correlated matching (up to 17% at p = 0.1%). On other random devices at the same spread, plain MWPM
  at d = 3 loses 7–13%, and on a more uneven chip (sigma = 1) up to 45% (d = 5) or 59% (d = 3)
  (`results/device_noise_sweep.csv`, p = 0.5%).
- **Recalibrating from data fixes it completely for plain matching.** Recalibrated MWPM ends
  within 1% of MWPM told the true noise on every device and spread tried, and is usually 1–7% *better*.
- **Networks suffer from miscalibration too.** At d = 5 the uniform-trained CNN is 4–14% worse on
  the device than after fine-tuning, about as much as matching loses (at d = 3, on this mild
  device, under 2%).
- **After both are updated, the ranking is the same as under uniform noise.** At d = 3 the
  fine-tuned MLP beats every matcher at every p (7–20% fewer errors than recalibrated MWPM,
  8–45% fewer than correlated MWPM told the true noise). At d = 5 the fine-tuned CNN beats
  recalibrated MWPM by 6–37% everywhere, and beats or ties correlated matching that assumes uniform
  noise. But correlated matching *told the true noise* ties it for p <= 0.4% and is 5% better for
  p >= 0.5% (McNemar p = 0.015 to 8e-12).
- **Honest conclusion: uneven per-qubit noise is not where neural decoders gain an edge.** Matching
  can be recalibrated in seconds from a few million shots, because this kind of noise still fits
  its model. The next test is noise that does *not* fit it (Figure 7).

### Fluctuating defects (Figure 7)

Some noise cannot be written into any fixed matching graph. Here, in each shot, with probability
0.5, one random qubit is 10x noisier for that shot only (`src/neural_qec/defects.py`; a crude
stand-in for things like cosmic-ray hits and two-level-system defects). The best a fixed matching
graph can do is use the *average* noise. The idea being tested: a network sees the
syndrome, so it might notice where the defect is and adapt to it within the shot. Every decoder
decodes the same held-out shots:

- matching built for uniform noise ("nominal"), and matching recalibrated from 2M mixture shots,
- **correlated matching built from the exact average noise**, the reference line (at d = 3 for
  p <= 0.2%, plain calibrated MWPM beats it, as in Figure 6),
- two **oracles** that are told which qubit was defective in each shot and use matching built for
  exactly that noise. Real hardware never tells you this. They show what knowing the defect is worth,
- the uniform-trained networks, and the same networks **fine-tuned on 20M defect shots**, never
  told where the defect is.

**What it says**

- **Knowing the defect is worth 3–13% to correlated matching** (oracle vs average noise: 0.87–0.97
  at d = 3, 0.92–0.96 at d = 5, significant at every p). On the shots that *have* a defect, at
  p = 0.5%, it removes 13% (d = 3) and 9% (d = 5) of the errors.
- **The networks do not learn to find the defect.** Fine-tuning on defect shots changed almost
  nothing: at d = 3 the MLP is unchanged except a 2% gain at p = 0.5%; at d = 5 the CNN improves
  1–5% (significant at 4 of 8 error rates). And the gain is not defect-specific. At p = 0.5% a
  defect multiplies every static matcher's LER by about the same factor (1.94–1.95 at d = 3, 1.50–1.53 at d = 5). The correlated oracle
  brings that factor down to 1.70 and 1.39. The fine-tuned networks stay at 1.93 and 1.53 (1.96
  and 1.53 before fine-tuning). At d = 5 the CNN's small gain is the same on shots with and
  without a defect (`results/fig7_defects_d<d>_split.csv`).
- **Why: a single syndrome barely reveals the defect.** A separate classifier trained only to
  spot the defect from the detection events (`experiments/defect_detectability.py`) gets an AUC of
  0.60 (d = 3) and 0.59 (d = 5) for "is there a defect?", where 0.5 is guessing. It names the right
  qubit in 21% (d = 3) and 15% (d = 5) of defect shots, against chance levels of 6% and 2%. At
  p = 0.5%, a 10x noisier qubit adds on average 0.5 (d = 3) to 0.9 (d = 5) extra faults per shot,
  on top of about 1 and 5 from the rest of the chip, so most defects leave no clear mark. This probe
  is a lower bound: a bigger model might extract more.
- **Ranking against matching.** At d = 3 the fine-tuned MLP still beats every matcher at every p,
  oracles included (0.65–0.91 vs average-noise correlated matching, 0.74–0.97 vs the correlated
  oracle). That comes from its general advantage at d = 3 (Figure 3), not from handling defects. At
  d = 5 the fine-tuned CNN beats every plain (uncorrelated) matcher at every p, the plain oracle
  included. It beats average-noise correlated matching for p <= 0.2% (0.74–0.86), ties it
  from 0.3% to 0.7%, and is 2% worse at 1% (p = 4e-4). The correlated oracle beats it by 5–7% for
  p >= 0.5% (McNemar p = 0.003 to 6e-24).
- **Honest conclusion: in this setup, per-shot defects do not give neural decoders an edge.**
  The defect is too faint in one shot for a network to find it. Real defects usually last many
  shots, and detecting them across shots is a different (and more promising) experiment
  (see NOTES.md, CHECK list).

## Figures

| | |
|---|---|
| ![Fig 1](results/fig1_matching_threshold.png) | **Figure 1. Matching baselines, d = 3, 5, 7.** Curves cross near the threshold (about 0.7% for MWPM). Low-p slopes of 1.84, 2.96 and 3.99 match the expected (d+1)/2. Correlated matching helps at d = 5 and 7 but *hurts* at d = 3 for low p (see NOTES.md). |
| ![Fig 2](results/fig2_training_curves.png) | **Figure 2. Training curves.** Validation LER vs training shots, with matching on the same validation shots as dashed lines. At d = 3 the MLP drops below MWPM's validation LER after about 4M shots and the CNN after about 5M; both level off near 1.5%. At d = 5 the CNN needs about 3x fewer shots than the MLP to reach the same LER, and ends (61M shots) level with correlated MWPM. |
| ![Fig 3](results/fig3_compare_d3.png) | **Figure 3. d = 3 comparison.** Left: LER vs p. Right: ratio to MWPM on the same shots, with paired 95% intervals. Both networks are below 1 at every p. |
| ![Fig 4](results/fig4_compare_d5.png) | **Figure 4. d = 5 comparison.** The CNN (60k training steps) is below MWPM at every p and tracks correlated MWPM. The MLP beats MWPM only at low p and loses at 1%. |
| ![Fig 5](results/fig5_decode_time.png) | **Figure 5. Decode time per shot** (log scale), batched throughput and single-shot latency, with 1 and 4 CPU threads for the networks. At equal threads (1), matching's throughput is 7x to 104x higher than the networks'. Even the 4-thread MLP is 2.4x (d = 5) to 6.7x (d = 3) slower than single-threaded matching. |
| ![Fig 6](results/fig6_miscalibrated.png) | **Figure 6. A miscalibrated device.** Left: the simulated chip, with each qubit's error-rate multiplier. Middle: LER vs p on device shots. Right: ratio to correlated MWPM told the true noise, on the same shots. Gray = matching that assumes uniform noise, green = recalibrated from data, blue/cyan = told the true noise, dashed hollow = network trained on uniform noise, solid = fine-tuned on the device. At d = 3 correlated matching is weak at low p (as in Figure 1), so plain MWPM sits below the reference line there. |
| ![Fig 7](results/fig7_defects.png) | **Figure 7. Fluctuating defects** (top d = 3, bottom d = 5). Left: LER vs p. Middle: ratio to correlated matching built from the average noise, on the same shots. Purple = oracles told which qubit is defective in each shot; dashed hollow = network trained on uniform noise, solid = fine-tuned on defect shots. Right: at p = 0.5%, LER on shots without (light) and with (dark) a defect. Only the oracles shrink the gap between the two bars. |

## Where the neural decoder loses (read this before quoting results)

- **Against correlated matching at d = 5.** The MLP is 22% to 26% worse for p >= 0.3% (McNemar p < 1e-7).
  The CNN is 4% worse at p = 1% (p = 2e-8) and statistically tied over most of the range. It only
  clearly wins at the lowest p, 0.1%. See `results/paired_vs_correlated.csv`.
- **The d = 5 MLP loses even to plain matching at p = 1%** (ratio 1.06, p = 1e-18).
- **On a miscalibrated device (Figure 6) the networks gain nothing extra.** They need fine-tuning
  (20M shots, 30 CPU-minutes for the d = 5 CNN) to recover from a stale noise model, while matching
  recovers fully from 2M shots in seconds. Afterwards the d = 5 CNN is 5% worse than correlated matching
  told the true noise for p >= 0.5%.
- **With fluctuating defects (Figure 7) the networks do not adapt.** Fine-tuning on defect shots
  does not shrink their defect penalty at all, while an oracle matcher that is told the defect does.
  At d = 5 the fine-tuned CNN is 2% worse than average-noise correlated matching at p = 1%, and
  5–7% worse than the correlated oracle for p >= 0.5%.
- **The networks are not told p, but matching is.** That is a handicap for the networks. On the other
  hand, both networks were trained on the same noise model they were tested on. On a mismatched or
  drifting noise model neither side's numbers here would hold.
- **Compute.** Training took minutes (d = 3) to over an hour (d = 5 CNN) of CPU time. Matching
  needs no training and works at any p, any distance and any noise model that Stim can describe.
- **Speed.** See Figure 5: with one thread each, matching's batched throughput is 7x to 104x
  higher, and its single-shot latency is 13x to 82x lower.
- **Scaling.** We could not try d >= 7 for the networks on a CPU budget. Matching handles d = 7 here in
  seconds (Figure 1).

## Resume and LinkedIn bullet templates

No numbers are filled in on purpose. Every placeholder names the file and row its value comes from,
so the bullet stays true if you re-run anything. Run `python experiments/summarize_results.py`
and copy the values.

- *Built PyTorch neural-network decoders (MLP, CNN) for the rotated surface code (d = 3, 5), trained on
  Stim simulations of circuit-level depolarizing noise, that lowered the logical error rate versus
  minimum-weight perfect matching by **[X]%** at d = 3 and **[W]%** at d = 5.*
  `[X]` = the "MLP ... % lower" headline for `fig3_compare_d3.csv` printed by `summarize_results.py` (p = 0.5%).
  `[W]` = the "CNN ... % lower" headline for `fig4_compare_d5.csv` printed by `summarize_results.py` (p = 0.5%).
- *Benchmarked neural (MLP, CNN) and matching decoders (PyMatching, correlated matching) on
  **[N]** million shared held-out shots, using Wilson confidence intervals and McNemar paired tests.*
  `[N]` = the sum of the `shots` column over the MWPM rows of `fig3_compare_d3.csv` and `fig4_compare_d5.csv`.
- *Found and documented where the neural decoder falls short: at d = 5 the best network only ties
  correlated matching (LER ratio **[Y]** at p = 0.5%, not significant) and decodes **[Z]x** slower
  than PyMatching on one CPU thread.*
  `[Y]` = the "vs Correlated MWPM" ratio of the CNN at d = 5, p = 0.005, in the `paired_vs_correlated.csv`
  block printed by `summarize_results.py`. Quote it with its interval; do not call it a win or a loss.
  `[Z]` = `us_per_shot_mean` of the network ÷ that of MWPM, mode `throughput`, threads 1, d = 5, in `fig5_decode_time.csv`.
- *Simulated a miscalibrated quantum chip (uneven per-qubit error rates) and showed that recalibrating
  matching from detector correlations recovers the **[M]%** a stale noise model costs, while a network
  fine-tuned on device data cuts errors a further **[R]%** below the recalibrated matcher at d = 5.*
  `[M]` = (ratio − 1) × 100 for "MWPM (nominal) vs MWPM (true noise)" at d = 5, p = 0.005, and
  `[R]` = (1 − ratio) × 100 for "CNN (device-trained) vs MWPM (calibrated)" at d = 5, p = 0.005, both printed
  by `summarize_results.py` from `fig6_miscalibrated_d5_pairs.csv`. If you use this bullet, be ready to say that
  correlated matching told the true noise still beats the network there.
- *Tested whether neural decoders adapt to per-shot qubit defects, using an oracle decoder as an upper
  bound and a classifier probe that showed a single syndrome barely reveals the defect (AUC **[A]**),
  explaining why fine-tuned networks gained no defect-specific advantage.*
  `[A]` = `detect_auc` at d = 5 in `results/defect_detectability.csv` (round to 2 digits). This is a
  negative result; say so. It shows you can design a control and explain a null result.
- *Wrote a 10-section learning guide and a 67-test pytest suite covering simulation, decoding and statistics.*

Interviewers will ask about the losses as much as the wins. LEARNING.md section 9 has the answers.

## Setup

Python 3.10+ (developed on 3.13). CPU is enough. Nothing here needs a GPU.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m pytest            # 67 tests, under a minute
```

`requirements.txt` pins the versions used for the results below (stim 1.16.0,
pymatching 2.4.0, torch 2.16.0, numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2).

## Reproduce

Trained checkpoints (`checkpoints/`, a few MB) and all result CSVs are committed, so you can
re-plot without retraining:

```bash
cd experiments
python fig1_matching_threshold.py --plot
python fig3_compare_d3.py --plot
python fig4_compare_d5.py --plot
python fig6_miscalibrated.py --plot
python fig7_defects.py --plot
python summarize_results.py          # prints every headline number from the CSVs
```

To regenerate everything from scratch (about 4.5 hours on a 4-core CPU), run `./run_all.sh`,
or the steps in it one at a time. Each experiment script's docstring says what it does
and what it writes.

## Repository layout

```
src/neural_qec/
  circuits.py        Stim memory circuit + noise model, detector error model
  sampling.py        sample shots; endless fresh-batch stream for training
  layout.py          detector -> (time, row, col) grid for the CNN
  matching.py        PyMatching baseline (MWPM, correlated MWPM)
  models.py          MLP and CNN architectures
  train.py           training loop (fresh Stim data, AdamW, cosine LR, validation)
  neural_decoder.py  wrap a model as a decoder; save/load checkpoints
  evaluate.py        shared-shot evaluation with adaptive stopping; CSV I/O
  stats.py           Wilson intervals, McNemar test, paired ratio interval
  noise.py           uneven per-qubit noise: the simulated 'device' for Figure 6
  calibration.py     recalibrate matching's edge weights from detection events (p_ij method)
  defects.py         fluctuating defects (one random qubit 10x noisier per shot), defect-aware oracle
  plotting.py        shared plot style
experiments/
  settings.py                  p sweep, shot budgets, seed policy (shared by all scripts)
  fig1_matching_threshold.py   Figure 1
  train_decoder.py             trains one model -> checkpoints/, results/training_*.csv
  fig2_training_curves.py      Figure 2
  fig3_compare_d3.py           Figure 3   (uses compare_common.py)
  fig4_compare_d5.py           Figure 4   (uses compare_common.py)
  fig5_decode_time.py          Figure 5
  paired_vs_correlated.py      re-decode the fig3/fig4 shots with correlated MWPM as the reference
  device_noise_sweep.py        how much a stale noise model costs matching, several devices
  train_device_decoder.py      fine-tune a trained network on device or defect shots
  fig6_miscalibrated.py        Figure 6
  fig7_defects.py              Figure 7
  defect_detectability.py      how much one syndrome reveals about the defect (supports Figure 7)
  summarize_results.py         headline numbers from the CSVs
  demo_error_chains.py         learning demo: inject errors, watch detectors fire
results/      CSV + PNG for every figure, training logs (cnn_d5_20k_steps/: the archived shorter CNN run)
checkpoints/  trained models
tests/        pytest suite for simulation, matching, statistics, evaluation, models, device noise, calibration, defects
```

## Method in one screen

- **Experiment**: `surface_code:rotated_memory_z`, rounds = d, d in {3, 5} (and 7 for matching only).
- **Noise**: every gate, reset, measurement and the start of every round gets
  depolarizing or flip noise of strength `p` (details in `circuits.make_memory_circuit`).
  Sweep: p = 0.1% to 1%, 8 points.
- **Baselines**: PyMatching MWPM built from Stim's detector error model at the *exact* `p`,
  plus PyMatching's correlated matching as a stronger reference.
- **Neural decoders**: input = detection events of one shot, output = logit for "logical
  observable flipped". Trained with binary cross-entropy on fresh Stim samples drawn from
  a mix of p in {0.2%, 0.3%, 0.5%, 0.7%, 1%}. The network is never told `p`. The
  checkpoint is picked on a separate validation set at p = 0.5%.
- **Evaluation**: for every (d, p), all decoders decode the same held-out shots (separate seed
  range). Sampling continues until every decoder has at least 300 logical errors, or a shot cap
  is hit (20M at d=3, 10M at d=5). Error bars are 95% Wilson intervals. Decoder-vs-MWPM
  comparisons use McNemar's exact test and a paired ratio interval.
- **Miscalibrated device (Figure 6)**: per-qubit error-rate multipliers (log-normal, sigma = 0.5,
  mean 1, fixed seed chosen before any result). Matching is built three ways: uniform model, recalibrated
  from 2M device shots (p_ij), true device model. Networks are fine-tuned from the uniform checkpoints on
  20M device shots. Separate seed ranges for calibration and device test shots (`experiments/settings.py`).
- **Fluctuating defects (Figure 7)**: per shot, with probability 0.5, one uniformly random qubit gets a 10x
  error-rate multiplier (both values fixed before any result). Shots are drawn from a mixture of Stim
  circuits, one per defect location. Oracles read the true defect location of each shot. Networks are
  fine-tuned from the uniform checkpoints on 20M mixture shots. Again, separate seed ranges.

## Limitations

- Small codes only (d = 3, 5). The interesting regime for real hardware is d >= 7, where
  matching still scales and neural decoders need far more data and compute.
- Simulated noise: uniform circuit-level depolarizing, plus uneven per-qubit rates (Figure 6) and
  per-shot fluctuating defects (Figure 7). Defects that persist across many shots, leakage, and real
  hardware data are not tested. Those are where a decoder that learns from data could matter most.
- Z-basis memory only. X-basis memory has the same structure but is not run.
- Decode times are from one 4-core CPU with no GPU and are not optimised. Only the
  ratios between decoders mean much.
- CPU-sized training budgets (minutes to about an hour per model). Longer training,
  hyperparameter search, or a recurrent/transformer architecture would likely help, especially at d = 5.

## References

See [LEARNING.md, section 10](LEARNING.md#10-further-reading).
