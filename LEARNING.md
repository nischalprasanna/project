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
  then fine-tuned on real Sycamore data.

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
  physics is (nearly) the same at every location, and generally scales better. State-of-the-art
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

RESULTS_SECTIONS_PLACEHOLDER
