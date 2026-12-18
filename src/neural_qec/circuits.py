"""Build noisy surface-code memory experiments with Stim.

A *memory experiment* asks: if we store one logical qubit for a while, how often
does it get corrupted? The circuit

1. prepares every data qubit in |0> (so the logical qubit is in logical |0>),
2. repeats ``rounds`` rounds of stabilizer measurements (the "syndrome extraction"),
3. measures every data qubit in the Z basis, and
4. declares one *logical observable*: the parity of the data qubits along one
   edge of the patch, which is the logical Z operator.

If the decoder's prediction of that observable's flip disagrees with what actually
happened, we count a *logical error*.

Stim ships a generator for exactly this circuit (``surface_code:rotated_memory_z``),
so we do not hand-write the gates. This module just fixes the noise model and
the conventions used everywhere else in the repo.

See LEARNING.md, sections 3 to 5, for the physics behind this file.
"""

from __future__ import annotations

import stim

#: The rotated surface code memory experiment in the Z basis. We only use Z memory.
#: X memory is the same circuit with the roles of X and Z swapped, so the decoding
#: problem has the same structure (see NOTES.md, "Why only Z-basis memory").
CODE_TASK = "surface_code:rotated_memory_z"


def make_memory_circuit(distance: int, p: float, rounds: int | None = None) -> stim.Circuit:
    """Return a rotated surface code memory circuit with circuit-level depolarizing noise.

    Noise model ("uniform circuit-level depolarizing", strength ``p``). Every
    noisy location gets the same probability ``p``:

    * after every CNOT: ``DEPOLARIZE2(p)``, meaning one of the 15 non-identity two-qubit
      Paulis, each with probability p/15,
    * after every Hadamard (single-qubit Clifford): ``DEPOLARIZE1(p)``, meaning X, Y or Z,
      each with probability p/3,
    * at the start of every round, on every data qubit: ``DEPOLARIZE1(p)``
      (a stand-in for idling errors),
    * before every measurement: ``X_ERROR(p)``, so the result is flipped with probability ``p``,
    * after every reset: ``X_ERROR(p)``, so the qubit starts flipped with probability ``p``.

    It does *not* add idle noise to data qubits while the ancillas are being measured.
    Run ``print(make_memory_circuit(3, 0.001))`` to see exactly where every noise
    channel sits.

    This is the standard benchmark noise model from Stim's getting-started notebook
    and many decoder papers, so our matching numbers can be compared with published
    curves (see NOTES.md for the caveats).

    Args:
        distance: Code distance ``d`` (odd, >= 3). The code corrects any
            ``(d - 1) // 2`` errors.
        p: Physical error rate, e.g. ``0.001`` for 0.1%.
        rounds: Number of syndrome-extraction rounds. Defaults to ``distance``,
            which is the usual convention because measurement errors also need
            ``d`` repetitions to be corrected.

    Returns:
        A ``stim.Circuit`` containing DETECTOR and OBSERVABLE_INCLUDE annotations.
    """
    if distance < 3 or distance % 2 == 0:
        raise ValueError(f"distance must be an odd integer >= 3, got {distance}")
    if not 0.0 <= p < 0.5:
        raise ValueError(f"p must be in [0, 0.5), got {p}")
    if rounds is None:
        rounds = distance
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")

    return stim.Circuit.generated(
        CODE_TASK,
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def detector_error_model(circuit: stim.Circuit) -> stim.DetectorErrorModel:
    """Convert a noisy circuit into its detector error model (DEM).

    The DEM lists every independent error mechanism in the circuit as
    "with probability q, flip these detectors (and maybe the logical observable)".
    It is the input PyMatching needs (see ``matching.py``).

    ``decompose_errors=True`` asks Stim to split errors that flip more than two
    detectors (for example a Y error, which is an X and a Z at once) into pieces that
    each flip at most two. Matching can only handle those "graphlike" pieces.
    """
    return circuit.detector_error_model(decompose_errors=True)
