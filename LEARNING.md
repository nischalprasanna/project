# Learning guide: from qubits to a neural decoder

This guide teaches the ideas behind this repo in the order you need them. Each section
ends with **In the code** (the exact files and functions that implement the idea) and
**Try it** (a few commands or questions to check your understanding). Sections 8 and 9
explain how to read every figure and list interview questions with answers.

Prerequisites: linear algebra at the level of "a matrix acts on a vector", basic
probability, and Python. No prior quantum-error-correction knowledge is assumed.

Contents

1. [Qubits and Pauli errors](#1-qubits-and-pauli-errors)
2. [Stabilizers: measuring errors without measuring the data](#2-stabilizers-measuring-errors-without-measuring-the-data)
3. [The rotated surface code](#3-the-rotated-surface-code)
4. [Syndromes, rounds and detectors](#4-syndromes-rounds-and-detectors)
5. [How Stim works](#5-how-stim-works)
6. [How matching decodes](#6-how-matching-decodes)
7. [Why a neural decoder can help, and what it costs](#7-why-a-neural-decoder-can-help-and-what-it-costs)
8. [Measuring and reading the results](#8-measuring-and-reading-the-results)
9. [Ten interview questions, with answers](#9-ten-interview-questions-with-answers)
10. [Further reading](#10-further-reading)

---

## 1. Qubits and Pauli errors

A qubit's state is a unit vector `a|0> + b|1>` with complex `a, b`. Errors are
unwanted operations on that vector. The four **Pauli operators** are the building
blocks:

| Pauli | Matrix          | Effect on `a|0> + b|1>`   | Name       |
|-------|-----------------|---------------------------|------------|
| I     | `[[1,0],[0,1]]` | nothing                   | identity   |
| X     | `[[0,1],[1,0]]` | `a|1> + b|0>`             | bit flip   |
| Z     | `[[1,0],[0,-1]]`| `a|0> - b|1>`             | phase flip |
| Y     | `iXZ`           | both at once (up to phase)| both       |

Why only Paulis? Any single-qubit error is a linear combination of I, X, Y, Z.
When we later *measure* which error happened (section 2), the measurement collapses
that combination onto one Pauli. So if a code can correct X, Y and Z on a qubit, it can
correct *any* error on that qubit. This is called **error discretization**, and it is
why the whole field talks in Paulis.

**The depolarizing channel** is the standard noise model: with probability `1 - p`
nothing happens, and with probability `p` a random non-identity Pauli is applied (X, Y or Z,
each `p/3`). The two-qubit version applies one of the 15 non-identity two-qubit Paulis
(`XI, IX, XX, XY, ...`), each with probability `p/15`. **Circuit-level noise** means
noise is attached to every operation in the actual error-correction circuit (gates,
resets, measurements, idling), not just to the data once per round. That is harder and
more realistic than "code-capacity" noise, where only the data qubits get errors.

**In the code**
- `src/neural_qec/circuits.py`, `make_memory_circuit`: the docstring lists exactly where
  each noise channel (`DEPOLARIZE1`, `DEPOLARIZE2`, `X_ERROR`) goes.

**Try it**
```bash
python -c "from neural_qec.circuits import make_memory_circuit; print(make_memory_circuit(3, 0.001))"
```
Find a `DEPOLARIZE2` after a `CX`, and an `X_ERROR` right before an `MR` (measure-and-reset).
Why is a measurement error modelled as an `X_ERROR` *before* a Z-basis measurement?

---

## 2. Stabilizers: measuring errors without measuring the data

You cannot just look at a qubit to check it: measuring `a|0> + b|1>` destroys `a` and `b`.
The trick is to measure **parities** of several qubits instead, which reveal errors but
not the stored information.

**Toy example, the 3-qubit repetition code.** Store a bit as `|000>` or `|111>`. Measure the
parities `Z1Z2` (do qubits 1 and 2 agree?) and `Z2Z3`. For both code states, both parities
are +1 ("agree"). A bit flip on qubit 1 makes `Z1Z2 = -1` and leaves `Z2Z3 = +1`. Each
single flip gives a different pattern:

| Error   | `Z1Z2` | `Z2Z3` |
|---------|--------|--------|
| none    | +1     | +1     |
| X on 1  | -1     | +1     |
| X on 2  | -1     | -1     |
| X on 3  | +1     | -1     |

That pattern is the **syndrome**. It tells you where the error is without telling you
whether the data was 0 or 1.

A **stabilizer** is an operator `S` (a product of Paulis) with `S|psi> = |psi>` for every
valid code state. Measuring `S` on an uncorrupted state always gives +1. A Pauli error
`E` that *anticommutes* with `S` (`SE = -ES`) flips that outcome to -1. A Pauli error that
commutes with every stabilizer is invisible. That is harmless if it is itself a stabilizer,
and a **logical error** if it changes the encoded information.

Stabilizers are measured with an extra **ancilla** (measure) qubit: reset it, apply CNOTs
between it and each data qubit in the stabilizer, then measure the ancilla. For
X-type stabilizers you wrap the ancilla in Hadamards. You can see exactly this pattern
(`R`, `H`, four layers of `CX`, `H`, `MR`) in the printed circuit.

**In the code**
- The printed circuit from section 1: every `MR` on an ancilla is one stabilizer measurement.

**Try it**
- In the repetition code, which two-qubit error gives the *same* syndrome as "X on 2"?
  (Answer: X on 1 and 3. A decoder that picks the most likely explanation guesses "X on 2"
  and gets it wrong. Decoders bet on the likeliest error.)

---

## 3. The rotated surface code

The surface code arranges data qubits on a `d x d` grid and measures two kinds of
stabilizers on the faces between them, in a checkerboard:

- **Z-type** stabilizers (products of Z on 4 neighbouring data qubits) detect **X** errors,
- **X-type** stabilizers (products of X) detect **Z** errors.

On the boundary the stabilizers have weight 2. The *rotated* layout uses `d^2` data qubits
and `d^2 - 1` measure qubits, so 17 qubits for d = 3 and 49 for d = 5. Here is the d = 3
patch with Stim's coordinates (`d` = data qubit, `Z`/`X` = measure qubit of that type,
x to the right, y downward):

```
        x=0    x=1    x=2    x=3    x=4    x=5    x=6
 y=0                  X
 y=1           d             d             d        <- logical observable: Z on this row
 y=2                  Z             X             Z
 y=3           d             d             d
 y=4    Z             X             Z
 y=5           d             d             d
 y=6                                X
```

**Logical operators and distance.** The logical observable in our experiment is the product of
Z on the top row of data qubits (`OBSERVABLE_INCLUDE` in the circuit). A chain of X errors running
*from the top boundary to the bottom boundary* (for example down the column x = 1) commutes with
every Z stabilizer, so no detector fires, but it flips that observable. That is a
logical error. The shortest such chain has `d` qubits, so we say the code has **distance d**.
Any pattern of fewer than `d/2` errors can be undone by a good decoder, because the
"cheapest" explanation of the syndrome is then the true one, up to stabilizers.

**Errors make pairs of defects.** A single X error in the middle of the patch flips the two Z
stabilizers next to it. A chain of X errors only flips the stabilizers at its two ends (the
middle ones are flipped twice, so they cancel). A chain that ends on a boundary shows only
one defect. The decoder's job is to pair up the defects (or match them to a boundary) so the
implied correction differs from the real error by a stabilizer, *not* by a logical operator.

**In the code**
- `experiments/demo_error_chains.py` injects these exact chains into a noiseless circuit.
  Its output:

  | Injected X errors           | Detectors that fire (x, y, t) | Logical flipped? |
  |-----------------------------|-------------------------------|------------------|
  | (3,3) in the bulk           | (2,2,3), (4,4,3)              | no               |
  | (1,1) at the corner         | (2,2,3)                       | yes              |
  | (1,1), (1,3)                | (0,4,3)                       | yes              |
  | (1,1), (1,3), (1,5) column  | none                          | **yes**: logical error |
  | (1,1), (3,1), (5,1) row     | (6,2,3)                       | yes              |

- `src/neural_qec/circuits.py`: `CODE_TASK` and `make_memory_circuit` (Stim generates the layout).
- `tests/test_circuits.py::test_code_distance_matches`: checks with Stim that the shortest
  undetectable logical error has exactly `d` faults, for d = 3, 5, 7.

**Try it**
- Run `python experiments/demo_error_chains.py`. Why does the corner error flip the logical
  but the bulk error does not? (The corner qubit is on the observable's row. To the
  decoder, the single defect at (2,2) is best explained by exactly that one error, so it would
  correct it.)
- Why is the row chain *not* a logical error that goes undetected? (It is made of X errors
  along the observable's own row. It anticommutes with a boundary stabilizer, so a
  detector fires and the decoder can fix it.)

---

## 4. Syndromes, rounds and detectors

Real measurements are noisy too, so we repeat stabilizer measurement for several **rounds**
(here `rounds = d`). That raises a problem: a single wrong *measurement* looks like a data
error. The fix is to look at *changes*:

> A **detector** is a parity of measurements that is deterministic (always 0) when there is no
> noise. For the surface code, detector = (stabilizer outcome in round t) XOR (same stabilizer in round t-1).

With detectors,

- a **data error** between rounds t-1 and t fires the two neighbouring stabilizers' detectors at
  time t, which is a pair separated in **space**,
- a **measurement error** in round t fires that stabilizer's detector at time t *and* at
  time t+1, which is a pair separated in **time**.

So errors are again "chains with defects at their ends", now in a 3D space-time lattice.
That is why decoding a d x d code over d rounds is a 3D problem.

The boundaries in time need care. In round 0 only the Z stabilizers have a known value,
because the data starts in |0>, so only Z detectors exist at t = 0. After the last round we measure
all data qubits in the Z basis and *reconstruct* the Z stabilizers from them, which gives
one more layer of Z-only detectors at t = d. Counting: for d = 3 that is
4 + 8 + 8 + 4 = **24 detectors**, and for d = 5 it is 12 + 4 x 24 + 12 = **120**.

The **syndrome** the decoder sees is the vector of all detector values for one run (a
**shot**). The **label** is whether the logical observable flipped. Only a simulator gives
you that label.

**In the code**
- Stim adds the `DETECTOR(x, y, t)` annotations for us. Find them in the printed circuit.
- `src/neural_qec/sampling.py`, `sample_shots`: returns `(detectors, observables)`.
- `src/neural_qec/layout.py`, `detector_layout`: maps each detector's `(x, y, t)` onto a
  `(d+1) x (d+1) x (d+1)` grid. The module docstring explains why `t = 0` and `t = d` are only half full.
- `tests/test_circuits.py::test_detector_count` checks the 24 and 120.
  `test_noiseless_circuit_has_no_detection_events` checks that detectors really are 0 without noise.

**Try it**
- Why does round 0 have no X-type detectors in a Z-basis memory experiment?
- `layout.to_grid` turns a flat vector into a 3D array. Fire detector 10 only, with
  `np.eye(24)[10:11]`, and find where it lands.

---

## 5. How Stim works

Stim is a simulator for **stabilizer circuits**: Clifford gates (H, S, CNOT), Pauli noise, and
Pauli measurements. Two ideas make it fast (about 1M d = 5 shots per 1.4 s on our CPU):

1. **Pauli frame simulation.** Stim simulates the circuit *once* without noise to get a
   reference result. For each shot it then only tracks the *difference* from the reference,
   a Pauli "frame", which is one X bit and one Z bit per qubit. Clifford gates map Paulis to
   Paulis (CNOT turns `X(control)` into `X(control) X(target)`), so pushing a frame through
   a gate is a couple of XORs. Stim packs many shots into each machine word and processes
   them with bitwise operations, so a single XOR advances many shots at once.
2. **Detectors are defined relative to the reference.** That is why a noiseless circuit gives
   all-zero detectors, and why the demo in section 3 uses `X_ERROR(1.0)` instead of an `X`
   gate: a gate is part of the reference and fires nothing.

**The detector error model (DEM).** Stim can also analyse the circuit symbolically: for every
possible fault (every Pauli that each noise channel can apply), it works out which detectors
that fault flips and whether it flips the observable. Faults with identical effects are
merged. Three real lines from the d = 3, p = 0.1% model:

```
error(0.00193118) D0 D1
error(0.00411959) D1 L0
error(0.000133387) D1 D5 ^ D4
```

The first means "with probability 0.0019 some fault flips detectors 0 and 1 (and nothing
else)". The second flips one detector *and the logical observable* `L0`: a boundary fault on
the observable's row. The third flips three detectors. `decompose_errors=True` splits such
faults into graphlike pieces (`D1 D5` and `D4`, joined by `^`), because matching can only
handle edges with at most two endpoints. Y errors, which flip an X-type and a Z-type check,
are the typical source.

**In the code**
- `src/neural_qec/circuits.py`, `detector_error_model`.
- `src/neural_qec/sampling.py`, `sample_shots` and `ShotStream` (fresh training batches).
- `tests/test_matching.py::single_fault_syndromes` walks the DEM to build one
  syndrome per fault.

**Try it**
```python
from neural_qec.circuits import make_memory_circuit, detector_error_model
dem = detector_error_model(make_memory_circuit(3, 0.001))
print(dem.num_errors)             # 286 distinct fault mechanisms at d=3
print(dem.shortest_graphlike_error())   # a minimal undetectable logical error: d faults
```

---

## 6. How matching decodes

**Minimum-weight perfect matching (MWPM)** is the standard surface-code decoder.

1. **Build a graph from the DEM.** Each detector is a node. Each (graphlike) fault is an edge
   between the one or two detectors it flips. A fault that flips a single detector gets an
   edge to a special **boundary** node. Edge weight = `log((1 - q) / q)` for fault probability `q`,
   so a likely fault is a cheap edge and an unlikely one an expensive edge.
2. **Find the cheapest explanation.** Given the detectors that fired, choose a set of edges
   such that every fired detector touches an odd number of chosen edges (and unfired ones an
   even number), with minimum total weight. For independent faults, the probability of a
   fault set `E` is `prod(1 - q) * prod_{e in E} q_e / (1 - q_e)`, so minimum total weight means
   maximum probability. This is solved exactly by Edmonds' blossom
   algorithm. PyMatching implements a fast variant called *sparse blossom*.
3. **Read off the prediction.** Each edge remembers whether its fault flips the logical
   observable. XOR those bits over the chosen edges and that is the decoder's guess.

**Where matching is not optimal.**
- It handles X-type and Z-type detectors as two *separate* graphs (a Y error has to be
  decomposed into an X piece and a Z piece). The correlation that a Y error creates, "if
  this X-type defect is here, a Z-type defect there is more likely", is lost.
- It picks the single most likely *error*, while the truly optimal decoder picks the most likely
  *logical class*, summing over all errors that lead to the same correction ("degeneracy").
- Weights assume independent faults. Hook errors and other correlated faults are only
  approximated.

**Correlated matching** (PyMatching's `enable_correlations=True`) decodes in two passes.
It uses the first matching to re-weight edges that are correlated with the chosen ones, and
then matches again. It recovers part of the Y-error information. In our runs it helps a lot at
d = 5 and 7, but at d = 3 it *fails on a few single faults* and loses to plain MWPM at low p
(see NOTES.md, "Findings").

**In the code**
- `src/neural_qec/matching.py`, `MatchingDecoder` (both modes).
- `tests/test_matching.py::test_mwpm_corrects_every_single_fault` feeds every single fault's
  syndrome to MWPM and checks that it is always corrected. `test_correlated_mwpm_single_faults`
  pins down where correlated matching is different.

**Try it**
- Why is the weight `log((1-q)/q)` and not just `q`? (Minimizing a *sum* of weights maximizes a
  *product* of odds `q/(1-q)`, which is the probability of the error pattern relative to "no error".)
- Why does correlated MWPM's d = 3 curve in Figure 1 have a shallower slope at low p?

---

## 7. Why a neural decoder can help, and what it costs

Decoding is a **classification** problem: given the syndrome `s` (a bit vector), predict
`y = 1` if the logical observable flipped. The *best possible* decoder outputs
`argmax_y P(y | s)`. That is maximum-likelihood decoding, and it is generally too expensive to
compute exactly.

A neural network trained with **binary cross-entropy** on simulated `(s, y)` pairs learns to
output an estimate of `P(y = 1 | s)` directly. Thresholding at 0.5 (logit 0) then approximates
the optimal decoder. Nothing in that recipe assumes independent X and Z errors or a matching
graph, so a network can in principle learn

- X/Z correlations from Y errors (which plain matching throws away),
- degeneracy (it learns the probability of the *logical outcome*, not of one error),
- noise that has no clean model at all, such as leakage, crosstalk and drift on real hardware. That
  is the motivation behind Google DeepMind's AlphaQubit, which was trained on simulator data and
  then fine-tuned on real Sycamore data. Sections 8.6 and 8.7 test two simple versions of this
  idea here.

**What it costs** (and what our results show at small scale):

- **Data hunger grows fast with distance.** There are `2^24` possible syndromes at d = 3 but
  `2^120` at d = 5. The network has to generalize from a tiny fraction of them, and the rare,
  high-weight syndromes that cause logical errors are exactly the ones it sees least.
- **It has to cope with noise strengths it was not tuned for.** Matching is told the exact
  `p` through its edge weights. Our networks are trained on a mix of `p` and are not told
  which one a shot came from.
- **Latency.** Superconducting qubits produce a round of syndromes about every microsecond. A
  real-time decoder must keep up or a backlog builds up. Batched GPU inference has
  high throughput but poor single-shot latency (Figure 5).
- **Architecture matters.** An **MLP** sees a flat vector and must learn every pattern at every
  position separately. A **CNN** reuses the same small filter everywhere, which builds in the fact that
  physics is (nearly) the same at every location, and generally scales better. Here, at d = 5, the
  CNN needed about 3x fewer training shots than the MLP (Figure 2). State-of-the-art
  decoders use recurrent or transformer models that process one round at a time.

**How we train** (`src/neural_qec/train.py`, module docstring):
- fresh Stim samples every step, so there is no fixed dataset to overfit,
- each batch drawn from one `p` in {0.2%, 0.3%, 0.5%, 0.7%, 1%},
- AdamW with warm-up and cosine decay, and binary cross-entropy loss,
- checkpoint chosen by validation LER at p = 0.5% on a separately seeded validation set,
- test shots for the figures come from yet another seed range (`experiments/settings.py`).

**In the code**
- `src/neural_qec/models.py`: `MLPDecoder`, `CNNDecoder`. The CNN docstring explains the
  stabilizer-type channel and why the head is fully connected rather than pooled.
- `src/neural_qec/train.py`: `TrainConfig`, `train_decoder`, `lr_at`.
- `src/neural_qec/neural_decoder.py`: `NeuralDecoder` (logit > 0 means flip), checkpoint save and load.
- `experiments/train_decoder.py`: the presets actually used (`PRESETS`).
- `tests/test_models.py::test_short_training_beats_no_decoding`: a 1500-step smoke test.

**Try it**
- Why does the CNN get a fully connected head instead of global average pooling? (Whether a
  chain flips the observable depends on *which boundary* it reaches, so position matters.)
- Train a tiny MLP for 2000 steps: `python experiments/train_decoder.py --kind mlp --distance 3 --steps 2000`
  (this overwrites `checkpoints/mlp_d3.pt`, so restore it with `git checkout checkpoints/` afterwards).

---

## 8. Measuring and reading the results

### 8.1 What exactly is measured

- **Logical error rate (LER) per shot**: the fraction of shots where the decoder's
  prediction of the observable flip is wrong. One shot = a whole d-round experiment, so
  this is "per d rounds", not per round. `stats.per_round_error_rate` converts it if you
  need a per-round number (for example to compare with papers that use a different number of rounds).
- **Error bars are 95% Wilson score intervals** (`stats.wilson_interval`). The usual
  `sqrt(p(1-p)/n)` bar is too small when only a few errors were seen, and has zero
  width at zero errors. Wilson's interval does not have those problems. A rule of thumb: the *relative*
  error of an LER estimate is about `1/sqrt(errors)`, so 300 errors gives about ±12% (at 95%).
- **Adaptive sampling** (`evaluate.evaluate_decoders`): keep sampling until every decoder has
  at least 300 errors, or a cap (20M shots at d = 3, 10M at d = 5). That is why low-p points
  use millions of shots and high-p points only 200k (one batch).
- **Paired comparison.** All decoders see the same shots. For decoder A vs MWPM we count
  `only_A` (A fails and MWPM does not) and `only_MWPM`. **McNemar's test** asks whether that split
  is consistent with 50/50 (`stats.mcnemar_p_value`). The **paired ratio interval**
  (`stats.paired_ratio_interval`) puts a confidence interval on `LER_A / LER_MWPM` using the
  same idea. Because the decoders agree on most shots, this is much more sensitive than
  checking whether two independent error bars overlap.
- **Held-out data.** Training batches, the validation set and the test shots come from
  disjoint seed ranges (`experiments/settings.py`), so the figures never use shots that
  the networks trained on or that picked their checkpoint.

### 8.2 Figure 1: matching baselines and the threshold (`results/fig1_matching_threshold.png`)

![Figure 1](results/fig1_matching_threshold.png)

How to read it:
- Both axes are logarithmic. A straight line means LER ∝ p^k, and the slope is k.
- **Below threshold** (left side), bigger codes are better: d = 7 < d = 5 < d = 3. **Above
  threshold** (right side), bigger codes are *worse*, because more qubits means more ways to fail.
  The crossing point is the **threshold**. Ours: plain MWPM curves cross at about 0.64% to 0.77%,
  correlated MWPM at about 0.76% to 0.89% (NOTES.md has how these were computed).
- **Slopes at low p** are 1.84, 2.96 and 3.99 for d = 3, 5, 7, close to `(d + 1) / 2` = 2, 3, 4.
  A distance-d code needs at least `(d + 1) / 2` faults to cause a logical error, so the leading term is
  `p^((d+1)/2)`. Seeing this slope is a strong sign that the simulation and decoder are right.
- Dashed lines (correlated MWPM) lie below solid lines at d = 5 and 7. At d = 3 the dashed line
  lies *above* the solid one at low p, with a shallower slope (1.41). That is the signature of a
  few single faults that correlated matching mis-corrects (section 6).

Code: `experiments/fig1_matching_threshold.py`. Data: `results/fig1_matching_threshold.csv`.

### 8.3 Figure 2: training curves (`results/fig2_training_curves.png`)

![Figure 2](results/fig2_training_curves.png)

How to read it:
- x axis: how many simulated shots the network has trained on (log scale). y axis:
  validation LER at p = 0.5% with Wilson bars. Dashed lines with shaded bands: MWPM and correlated
  MWPM on the *same* validation shots.
- **d = 3 (left):** the networks cross below MWPM after about 4M (MLP) and 5M (CNN) shots and level off at about
  1.47% (MLP) and 1.50% (CNN), against 1.70% for MWPM. The flattening means more data alone
  will not help much. We are probably near the best a decoder can do at d = 3 for this noise.
  CHECK: comparing with an exact maximum-likelihood decoder would confirm that.
- **d = 5 (right):** the CNN improves much faster per shot than the MLP. It needs 2.4x to 3.3x
  fewer training shots to reach the same validation LER (for example 15M vs 49M shots to reach
  1.5%). That is the payoff of building translation invariance into the architecture. The MLP
  flattens near 1.33%, barely below MWPM's 1.37%. The CNN, trained for 60k steps (61M shots), is
  still edging down at the end and finishes at 1.07%, level with correlated MWPM (1.10%) on the
  same validation shots. A first CNN run of 20k steps stopped at 1.41% and lost to MWPM at high p
  (archived in `results/cnn_d5_20k_steps/`, see NOTES.md). Same network, 3x the steps, 24% lower
  validation LER: at d = 5, **training budget mattered as much as the architecture**.

Code: `experiments/fig2_training_curves.py`, `experiments/train_decoder.py`.
Data: `results/training_*.csv`, `results/fig2_matching_on_validation.csv`.

### 8.4 Figures 3 and 4: neural decoders vs matching (`results/fig3_compare_d3.png`, `results/fig4_compare_d5.png`)

![Figure 3](results/fig3_compare_d3.png)
![Figure 4](results/fig4_compare_d5.png)

How to read them:
- **Left panel**: absolute LER vs p for every decoder, with Wilson bars. Curves sit close
  together on a log scale, so it is hard to see who wins here.
- **Right panel**: each decoder's LER divided by MWPM's, *on the same shots*, with the paired 95%
  interval. Below the black line at 1 means better than MWPM. If the bar does not touch 1,
  the difference is significant (the McNemar p-value in the CSV says the same thing).

What they show:
- **d = 3:** both networks beat MWPM at every p, by 11% to 21% (MLP) and 8% to 19% (CNN). Every
  point has McNemar p < 1e-10, and the networks also have a lower LER than correlated MWPM at
  every p, on the same shots (ratios 0.53 to 0.94, all McNemar p < 1e-15, in
  `results/paired_vs_correlated.csv`). They win
  even at p = 0.1% and 0.15%, which were *not* in the training mix, so they generalized
  downward. The MLP is a little better than the CNN at d = 3. With only 24 inputs, the MLP's
  extra flexibility costs nothing.
- **d = 5:** the picture splits. The CNN beats MWPM at every p (ratio 0.62 at p = 0.1% up to 0.90
  at 1%, all McNemar p < 1e-11). But correlated MWPM, the stronger baseline, is also 13% to 27%
  better than MWPM here, and the CNN's curve lies almost on top of it.
  `experiments/paired_vs_correlated.py` re-decodes exactly the same shots with correlated MWPM as
  the reference (`results/paired_vs_correlated.csv`). Against it, the CNN is clearly better only
  at p = 0.1% (ratio 0.72, p = 3e-11), clearly worse at p = 1% (1.04, p = 2e-8), and tied in between.
  The MLP beats MWPM below 0.5%, ties it at 0.5% to 0.7% and loses at 1% (ratio 1.06). Against
  correlated MWPM it is 22% to 26% worse from p = 0.3% up. Two lessons: a fully connected network
  that is enough for 24 inputs does not scale well to 120, and beating plain MWPM is not the same
  as beating the best matching decoder. Always ask which baseline a "beats matching" claim used.
- **A note on multiple tests.** The paired-vs-correlated table has 16 tests at d = 5. Two of them
  (CNN at 0.2%, better, and at 0.7%, worse) have p of about 0.03 to 0.04, which a Bonferroni
  correction (multiply by 16) would not call significant. Read those two points as ties.

Code: `experiments/fig3_compare_d3.py`, `experiments/fig4_compare_d5.py`, `experiments/compare_common.py`.
Data: `results/fig3_compare_d3.csv`, `results/fig4_compare_d5.csv`. For a readable table, run
`python experiments/summarize_results.py`.

### 8.5 Figure 5: decode time (`results/fig5_decode_time.png`)

![Figure 5](results/fig5_decode_time.png)

How to read it:
- Log-scale bars, microseconds per shot at p = 0.5%. Lighter bars are d = 3 and darker bars d = 5.
- **Left, throughput**: decode 100k shots in one call. **Right, latency**: one shot per call.
- PyMatching is single-threaded. Neural decoders are shown with 1 and 4 CPU threads, and
  the 1-thread bars are the fair comparison.

What it shows (this machine, see NOTES.md):
- Matching is the fastest everywhere: 0.22 µs/shot batched at d = 3 and 2.2 µs at d = 5. With
  1 thread, the MLP is about 7x to 19x slower batched and the CNN 50x to 100x slower.
- Single-shot latency is where neural networks on a CPU look worst: tens to hundreds of
  microseconds per call, mostly PyTorch overhead. A superconducting chip produces a new round about
  every microsecond, so a real-time neural decoder needs dedicated hardware (FPGA/ASIC) or a
  much smaller model. That is an active research area.
- Correlated matching costs about 2.5x to 3x plain matching in throughput.
- The d = 5 CNN bars were timed with the first (20k-step) checkpoint. The 60k-step model has the
  same architecture and the same number of operations per shot, so its timing is the same.

Code: `experiments/fig5_decode_time.py`. Data: `results/fig5_decode_time.csv`.

### 8.6 Figure 6: a miscalibrated device (`results/fig6_miscalibrated.png`)

![Figure 6](results/fig6_miscalibrated.png)

**The idea.** Matching is only as good as its noise model: the edge weights `log((1-q)/q)`
come from the error probabilities `q` you give it (section 6). On a real chip every qubit has
its own error rates, and they drift. If you keep decoding with an old model, the decoder is
*miscalibrated*. A neural decoder has the same problem in a different form: it learned the
noise it was trained on.

**The simulated device** (`src/neural_qec/noise.py`). `sample_device` gives every qubit an
error-rate multiplier drawn from a log-normal distribution (sigma = 0.5), rescaled to mean 1, so
the average error rate is still p. `device_circuit` rewrites the uniform Stim circuit so every
noise channel on qubit `q` has probability `p * m[q]`. Look at the left panels of Figure 6: blue
qubits are better than average, red ones worse.

**Fixing matching from data** (`src/neural_qec/calibration.py`). On hardware you only see
detection events, never the errors. But if two detectors share an error mechanism, they fire
*together* more often than chance, and the excess tells you that mechanism's probability (the
"p_ij" formula in the module docstring). `calibrated_matching` keeps the uniform model's graph
(which detectors are connected, which edges flip the logical) and replaces every weight with
one estimated from 2M device shots. `tests/test_noise_and_calibration.py` checks it recovers
the exact probabilities on a repetition code, where the formula is exact.

**Fixing the network from data** (`experiments/train_device_decoder.py`). Start from the
uniform-trained network and keep training on device shots at a lower learning rate. This
"pretrain on simulation, fine-tune on the device" recipe is the one AlphaQubit used.

How to read it:
- One row per distance. Left: the chip. Middle: LER vs p on device shots, as in Figures 3/4.
- Right: every decoder's LER divided by that of *correlated matching told the true device
  noise*, on the same shots. That is the strongest matcher at d = 5, and a stand-in for the best
  recalibration anyone could do. Below 1 = better than it.
- Colors: gray = matching that assumes uniform noise ("nominal"), green = recalibrated from data,
  blue/cyan = told the true noise, dashed hollow = network trained only on uniform noise,
  solid = the same network fine-tuned on the device.

What it shows:
- **Miscalibration hurts everyone, by similar amounts.** At d = 5 the nominal matchers are 4–10%
  (plain) and 5–15% (correlated) worse than when told the true noise, and the uniform-trained CNN
  is 4–14% worse than after fine-tuning. At d = 3 this device happens to be mild for plain matching
  and the MLP (under 2%), but correlated matching still loses up to 17% at p = 0.1%: it leans on the
  error probabilities harder than plain matching does. `results/device_noise_sweep.csv` shows other devices and bigger spreads: up to 45%
  (d = 5) or 59% (d = 3) for nominal matching at sigma = 1.
- **Recalibration fully rescues plain matching.** Green sits on or below blue everywhere. The
  data-estimated weights are even up to 7% *better* than the "true" ones. My guess (not verified,
  see NOTES.md) is that pair statistics also absorb part of the X/Z correlation that the standard
  model splits apart.
- **After updating both, nothing changes in the ranking.** d = 3: the MLP beats every matcher at
  every p. d = 5: the CNN beats recalibrated plain matching by 6–37%, but correlated matching told the
  true noise ties it at low p and is 5% better for p >= 0.5%.
- **Lesson.** Uneven but *static* per-qubit noise still fits matching's model (independent
  errors on a graph), so matching can be fixed cheaply from data. Neural decoders should only gain an
  edge on noise that does not fit that model at all. This experiment does not test such noise.

Code: `src/neural_qec/noise.py`, `src/neural_qec/calibration.py`, `experiments/train_device_decoder.py`,
`experiments/fig6_miscalibrated.py`, `experiments/device_noise_sweep.py`.
Data: `results/fig6_miscalibrated_d3.csv`, `results/fig6_miscalibrated_d5.csv` (and `_pairs.csv`
files for every decoder-vs-decoder comparison), `results/device_noise_sweep.csv`.

### 8.7 Figure 7: fluctuating defects (`results/fig7_defects.png`)

![Figure 7](results/fig7_defects.png)

**The idea.** Figure 6's noise was uneven but *fixed*, so one set of matching weights fit it. Now
let the noise change from shot to shot: in each shot, with probability 0.5, one random qubit is
10x noisier (a rough stand-in for a qubit briefly coupling to a defect, or a cosmic-ray hit). No
single matching graph is right for every shot. The best a static matcher can do is weights for
the *average* noise. A decoder that looks at the syndrome could, in principle, notice "the
detectors around qubit 12 are firing a lot, so qubit 12 is probably the bad one" and adjust. That
is the hoped-for neural advantage.

**How it is simulated** (`src/neural_qec/defects.py`). A Stim circuit has fixed probabilities, so
`DefectMixture` builds one circuit per case: no defect, or a defect on qubit `q` (made with
`noise.device_circuit`, multiplier 10 on `q` only). `MixtureSampler` picks a case for every shot,
samples each case with its own Stim sampler, shuffles, and remembers which case each shot came from
(`last_keys`).

**The oracle** (`DefectAwareMatching`). For every shot, decode with matching built for exactly that
shot's noise. That is cheating, since hardware never tells you where the defect is. But it gives
an upper bound on what adapting to the defect can be worth to matching. Without it, a small
network gain could not be judged: small compared with what?

**The defect penalty.** At p = 0.5%, the right panels split the LER into shots without a defect
(light bars) and with one (dark bars). Divide dark by light and you get the *defect penalty*. A
decoder that adapts to defects should have a smaller penalty, not just a lower LER overall. That is
how to tell "the network handles the defect" apart from "the network is better in general".

**The probe** (`experiments/defect_detectability.py`). A separate classifier, with the same MLP
architecture, is trained on the same detection events to answer "is there a defect, and on which
qubit?". If it can barely tell, no decoder has much to adapt to.

How to read it:
- One row per distance. Left: LER vs p. Middle: every decoder's LER divided by that of correlated
  matching built from the *average* noise, on the same shots (below 1 = better). Right: the split.
- Purple = the oracles. Dashed hollow = network trained only on uniform noise. Solid = the same
  network fine-tuned on 20M defect shots (it is never told where the defect is).

What it shows:
- **Knowing the defect helps matching.** The correlated oracle makes 3–13% fewer errors than
  average-noise correlated matching at every p and both distances. On the defect shots alone, at
  p = 0.5%, it removes 13% (d = 3) and 9% (d = 5) of the errors.
- **The networks do not adapt.** Defect penalties at p = 0.5%:

  | | static matchers | correlated oracle | network, uniform-trained | network, defect-trained |
  |---|---|---|---|---|
  | d = 3 | 1.94–1.95 | 1.70 | 1.96 | 1.93 |
  | d = 5 | 1.50–1.53 | 1.39 | 1.53 | 1.53 |

  Fine-tuning barely moved the networks (at most 5% overall, at d = 5), and it did not shrink the
  penalty the way the oracle does.
- **Why: one syndrome barely reveals the defect.** The probe's AUC for "is there a defect?" is
  0.60 (d = 3) and 0.59 (d = 5), where 0.5 is guessing. It names the right qubit in 21% and 15% of
  defect shots (chance: 6% and 2%), and even on its 10% most confident defect shots it is right
  only 40% and 37% of the time. The reason is simple counting: at p = 0.5%, a 10x noisier qubit
  adds on average 0.5 (d = 3) to 0.9 (d = 5) extra faults per shot, on top of about 1 and 5 from the
  rest of the chip. Most defects leave little or no mark in a single shot.
- **Ranking.** At d = 3 the MLP still beats every matcher at every p, oracles included. That is its
  general d = 3 advantage (section 8.4), which is bigger than what knowing the defect is worth. At
  d = 5 the CNN beats average-noise correlated matching at p <= 0.2%, ties it from 0.3% to 0.7%,
  loses by 2% at 1%, and loses by 5–7% to the correlated oracle for p >= 0.5%.
- **Lesson.** To adapt to a defect, a decoder needs evidence of it, and one shot of d rounds holds
  very little. Real defects usually last for many shots. A decoder that collects evidence *across*
  shots (or over many more rounds) could find them, and so could matching with a monitor that
  reweights edges on the fly. That is the next experiment (NOTES.md, CHECK list). This negative result
  is still worth having, because it comes with a control (the oracle) and an explanation (the probe).

Code: `src/neural_qec/defects.py`, `experiments/train_device_decoder.py --noise defect`,
`experiments/fig7_defects.py`, `experiments/defect_detectability.py`.
Data: `results/fig7_defects_d3.csv`, `results/fig7_defects_d5.csv` (plus `_pairs.csv` and
`_split.csv`), `results/defect_detectability.csv`.

---

## 9. Ten interview questions, with answers

1. **What is a stabilizer, and why measure stabilizers instead of the qubits?**
   A stabilizer is a product of Paulis that leaves every valid code state unchanged
   (eigenvalue +1). Measuring it reveals whether an error anticommuting with it occurred, without
   revealing (or destroying) the encoded logical state. Measuring the data qubits directly would
   collapse the superposition you are trying to protect.

2. **What does the code distance mean, and what does going from d = 3 to d = 5 buy you?**
   The distance is the minimum number of single-qubit errors that can cause an undetectable
   logical error. A distance-d code corrects any `(d-1)/2` errors, and below threshold the
   logical error rate falls like `p^((d+1)/2)`. In Figure 1 the low-p slopes are 1.84, 2.96 and 3.99
   for d = 3, 5, 7. At p = 0.1%, MWPM goes from 8.0e-4 (d=3) to 1.3e-4 (d=5) to 1.8e-5 (d=7).

3. **What is a detector, and why not decode the raw stabilizer measurements?**
   A detector is a parity of measurements that is deterministic without noise. Here it is the
   change of one stabilizer between consecutive rounds. Using changes makes a measurement error look like a
   pair of defects separated in time, and a data error like a pair separated in space. So both
   become "chains with endpoints" that a decoder can pair up.

4. **What is the threshold, and how did you estimate it?**
   The physical error rate below which bigger codes give lower logical error rates. Above it,
   adding qubits hurts. I read it from where the d = 3, 5, 7 curves cross: about 0.7% for MWPM under
   this noise model (crossings between 0.64% and 0.77%). A precise number needs bigger codes and a
   finite-size scaling fit.

5. **How does MWPM decoding work, and where does it fall short?**
   It turns Stim's detector error model into a graph (detectors are nodes, faults are edges weighted
   `log((1-q)/q)`, plus a boundary node), then finds the minimum-weight set of edges that explains
   the fired detectors, using the blossom algorithm. Its weaknesses: X and Z errors are matched
   independently, so Y-error correlations are lost, and it finds the most likely *error* rather than
   the most likely *logical class*. Correlated matching partly fixes the first.

6. **Why can a neural network beat matching at d = 3, and why is d = 5 harder?**
   The network estimates `P(logical flip | syndrome)` directly, so it can use X/Z correlations and
   degeneracy that matching ignores. At d = 3 there are only 24 detectors, so a few million
   training shots are enough. Ours reached 15.1% (MLP) and 12.6% (CNN) lower LER than MWPM at p = 0.5%
   on held-out shots (`results/fig3_compare_d3.csv`). At d = 5 there are 120 detectors and
   2^120 possible syndromes, logical errors are rarer, and the network has to learn longer-range
   structure. Our d = 5 MLP, given even more training shots (82M), only matches MWPM at p = 0.5%
   (2.4% lower, not significant). A CNN, which reuses the same weights at every position just as the
   code repeats the same stabilizers, learned about 3x faster per shot. After 61M training shots it
   reached 18.6% lower LER than MWPM (`results/fig4_compare_d5.csv`), but that only *ties*
   correlated matching (`results/paired_vs_correlated.csv`). So at d = 5 the architecture and the
   training budget both matter, and the honest baseline is correlated matching, not plain MWPM.

7. **How did you make the comparison fair?**
   Same held-out shots for every decoder, disjoint seed ranges for training, validation and test,
   paired statistics (McNemar's test and a paired ratio interval), and 95% Wilson intervals. I also added
   correlated matching as a stronger baseline and tested the networks against it on the same shots,
   so the network is not only compared to the weakest option. Matching is given the exact noise strength, and the networks are not.

8. **Why Wilson intervals, and how many shots do you need?**
   The normal-approximation interval breaks down when few errors are observed (zero width at
   zero errors). Wilson's interval stays honest. The relative precision depends mainly on the number
   of *errors*, about `1/sqrt(k)`, so I sampled until each decoder had at least 300 errors. At d = 5,
   p = 0.1% that took 3.8M shots.

9. **Could your neural decoder run in real time on a quantum computer?**
   Not as is. Superconducting devices produce a syndrome round about every microsecond. On a
   CPU my MLP takes about 35 µs (d = 3) to 180 µs (d = 5) per single shot with one thread, and
   PyMatching about 2.7 to 5 µs (Figure 5). Batched throughput is better (about 4 to 16 µs/shot with
   1 thread), but latency is what matters for real-time feedback. Real deployments use FPGAs,
   ASICs or GPUs, and smaller or streaming architectures.

10. **What would you do next?**
    Test defects that *persist* across many shots. Figure 6 showed that static per-qubit noise is
    fixed cheaply by recalibrating matching, and Figure 7 showed that a defect lasting only one shot
    leaves too faint a trace for any decoder to find. A defect that lasts for thousands of shots can
    be spotted from accumulated statistics, and that is where a learning decoder (or an adaptive
    matcher) could pull ahead. Also: train the d = 5 CNN longer (its curve was still edging down at 61M shots, and tripling the
    steps already moved it from losing to MWPM at high p to tying correlated matching), try a recurrent or transformer decoder that
    processes one round at a time (as AlphaQubit does), test on X-basis memory and more rounds,
    compare against an exact maximum-likelihood decoder at d = 3, and fine-tune on noise models with
    correlated or leakage errors, where matching's assumptions break down more.

**Bonus. Your decoder's noise model is out of date. Is a neural decoder the answer?**
   Not for the kind I tested. On a simulated chip with uneven per-qubit error rates
   (Figure 6), a stale model cost matching 4–10% at d = 5 and cost a uniform-trained network a
   similar 4–14%. Matching was fully fixed by re-estimating its edge weights from detector
   correlations in 2M shots (seconds of compute). The network needed 20M shots and 30 minutes of
   fine-tuning. Afterwards the ranking was the same as with uniform noise. Networks should help most
   when the noise breaks matching's assumptions (correlated or fluctuating errors), not when it
   only changes the weights.

**Bonus 2. You fine-tuned your network on fluctuating defects and it did not improve. Did the
network fail, or is the task impossible?**
   I used two controls to tell. First, an oracle matcher that is told the defect location makes
   3–13% fewer errors, so there *is* something to gain. Second, I split the error rate into shots
   with and without a defect: the network's defect penalty stayed at the static matcher's level
   (1.53x at d = 5), while the oracle's dropped to 1.39x. So the network did not adapt. To find out
   why, I trained a separate classifier just to detect the defect from the syndrome. Its AUC was
   only about 0.6, because a 10x noisier qubit adds less than one extra fault per shot. The limit is
   mostly the information in a single shot, not the network. That probe is a lower bound, though, so
   I would not claim it is strictly impossible. The fix is to give the decoder more evidence, such as
   defects that persist across shots.

---

## 10. Further reading

- C. Gidney, *Stim: a fast stabilizer circuit simulator*, Quantum 5, 497 (2021). Also
  Stim's [getting-started notebook](https://github.com/quantumlib/Stim/blob/main/doc/getting_started.ipynb),
  which builds the same kind of threshold plot as Figure 1.
- O. Higgott, *PyMatching: A Python package for decoding quantum codes with minimum-weight perfect
  matching* (arXiv:2105.13082), and O. Higgott and C. Gidney, *Sparse Blossom: correcting a million errors
  per core second with minimum-weight matching* (arXiv:2303.15933).
- A. G. Fowler, M. Mariantoni, J. M. Martinis, A. N. Cleland, *Surface codes: Towards practical
  large-scale quantum computation*, Phys. Rev. A 86, 032324 (2012). The classic long introduction.
- E. Dennis, A. Kitaev, A. Landahl, J. Preskill, *Topological quantum memory*, J. Math. Phys. 43,
  4452 (2002). Where matching-based decoding of the surface code comes from.
- A. G. Fowler, *Optimal complexity correction of correlated errors in the surface code*
  (arXiv:1310.0863). The idea behind correlated matching.
- G. Torlai and R. G. Melko, *Neural Decoder for Topological Codes*, Phys. Rev. Lett. 119, 030501
  (2017). One of the first neural decoders.
- J. Bausch et al., *Learning high-accuracy error decoding for quantum processors*, Nature 635,
  834 (2024). AlphaQubit: a recurrent transformer decoder trained on simulated and then real data.
- Google Quantum AI, *Quantum error correction below the surface code threshold*, Nature 638, 920
  (2025). Real hardware where d = 7 beats d = 5 beats d = 3, with real-time decoding.
