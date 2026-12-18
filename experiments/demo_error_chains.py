"""Learning demo (not a figure): inject hand-picked X errors and see what the detectors say.

Takes a *noiseless* d=3 memory circuit, inserts ``X_ERROR(1.0)`` (an X flip that
always happens) on chosen data qubits right before the final measurement, then reports
which detectors fire and whether the logical observable flipped.

Why ``X_ERROR(1.0)`` and not an ``X`` gate? Stim's detector sampler measures everything
*relative to a noiseless reference run of the same circuit*. A deterministic ``X`` gate
is part of that reference, so it would fire nothing. A noise channel is not.

Run:  python experiments/demo_error_chains.py
See LEARNING.md sections 3 and 4.
"""

import stim

from neural_qec.circuits import make_memory_circuit

CASES = [
    ("single X in the bulk at (3,3)", {(3, 3)}),
    ("single X at the corner (1,1)", {(1, 1)}),
    ("X chain (1,1),(1,3)", {(1, 1), (1, 3)}),
    ("X chain down column x=1", {(1, 1), (1, 3), (1, 5)}),
    ("X chain along row y=1", {(1, 1), (3, 1), (5, 1)}),
]


def inject(circuit: stim.Circuit, data_xy: dict[int, tuple], chain: set) -> stim.Circuit:
    """Return a copy of ``circuit`` with X_ERROR(1) on ``chain`` just before the final data measurement."""
    flat = circuit.flattened()
    n_measure = sum(1 for inst in flat if inst.name == "M")
    out, seen = stim.Circuit(), 0
    for inst in flat:
        if inst.name == "M":
            seen += 1
            if seen == n_measure:
                out.append("X_ERROR", [q for q, xy in data_xy.items() if xy in chain], 1.0)
        out.append(inst)
    return out


def main() -> None:
    circuit = make_memory_circuit(3, 0.0)
    coords = circuit.get_final_qubit_coordinates()
    data_xy = {q: (int(x), int(y)) for q, (x, y) in coords.items() if x % 2 == 1}  # data qubits have odd coords
    print("Data qubits (x, y):", sorted(data_xy.values()))
    print("Detectors are listed as (x, y, t); t = 3 is the layer built from the final data measurement.\n")
    for name, chain in CASES:
        noisy = inject(circuit, data_xy, chain)
        det, obs = noisy.compile_detector_sampler().sample(1, separate_observables=True)
        dcoords = noisy.get_detector_coordinates()
        fired = [tuple(int(v) for v in dcoords[i]) for i in det[0].nonzero()[0]]
        print(f"{name:<32} fired detectors: {str(fired):<26} logical flipped: {bool(obs[0, 0])}")


if __name__ == "__main__":
    main()
