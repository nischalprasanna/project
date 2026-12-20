"""Measure logical error rates and decode times of several decoders on the same shots.

The main function is :func:`evaluate_decoders`. It keeps drawing fresh shots from the
circuit, decodes every batch with *every* decoder, and stops once each decoder has
made at least ``max_errors`` logical errors, or after ``max_shots`` shots. Why it works
this way:

* **Same shots for every decoder.** Differences between decoders are then never caused
  by one decoder getting luckier samples, and a paired test applies
  (see ``stats.paired_comparison``).
* **Stop on an error count, not a fixed shot count.** The relative error bar
  of a rate estimate depends mostly on how many errors you saw (about
  ``1 / sqrt(errors)``), not on how many shots you ran. At low physical error rates
  logical errors are rare, so we need far more shots there. This is the same idea
  as ``sinter``'s ``max_errors``.

Any object with a ``name`` attribute and a ``decode(detectors) -> predictions``
method counts as a decoder (see ``matching.MatchingDecoder`` and
``neural_decoder.NeuralDecoder``).
"""

from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import stim

from neural_qec.stats import mcnemar_p_value, wilson_interval


class Decoder(Protocol):
    name: str

    def decode(self, detectors: np.ndarray) -> np.ndarray: ...


@dataclass
class DecoderResult:
    """Outcome of evaluating one decoder at one (distance, p) point.

    ``vs_ref_*`` compare against the reference decoder on the same shots:
    ``vs_ref_only_this`` is the number of shots where only this decoder failed,
    ``vs_ref_only_ref`` the number where only the reference failed.
    """

    decoder: str
    distance: int
    p: float
    shots: int
    errors: int
    ler: float
    ci_low: float
    ci_high: float
    us_per_shot: float
    vs_ref_only_this: int = 0
    vs_ref_only_ref: int = 0
    vs_ref_p_value: float = 1.0


def evaluate_decoders(
    circuit: stim.Circuit,
    decoders: list[Decoder],
    *,
    distance: int,
    p: float,
    max_shots: int,
    max_errors: int,
    batch_size: int = 100_000,
    seed: int = 0,
    reference: str | None = None,
    pairs: dict | None = None,
) -> list[DecoderResult]:
    """Evaluate ``decoders`` on shared shots drawn from ``circuit``.

    Args:
        circuit: Noisy memory circuit to sample from.
        decoders: Objects with ``name`` and ``decode``.
        distance, p: Stored in the results for bookkeeping.
        max_shots: Hard cap on the number of shots.
        max_errors: Stop early once *every* decoder has at least this many errors.
        batch_size: Shots per batch. The last batch is trimmed so we never exceed ``max_shots``.
        seed: Seed for the shot sampler. Use a seed that training never used, so the
            test shots are held out.
        reference: Name of the decoder to compare the others against (paired test).
            Defaults to the first decoder.
        pairs: Optional empty dict. If given, it is filled with
            ``{(name_a, name_b): (only_a, only_b)}`` for every ordered pair of decoders:
            the number of shots where only ``a`` failed and where only ``b`` failed. Use it
            when one reference is not enough (``experiments/fig6_miscalibrated.py``).

    Returns:
        One :class:`DecoderResult` per decoder, in input order.
    """
    if not decoders:
        raise ValueError("need at least one decoder")
    names = [d.name for d in decoders]
    if len(set(names)) != len(names):
        raise ValueError(f"decoder names must be unique: {names}")
    reference = reference or names[0]
    if reference not in names:
        raise ValueError(f"reference {reference!r} not in {names}")

    sampler = circuit.compile_detector_sampler(seed=seed)
    shots = 0
    errors = {n: 0 for n in names}
    seconds = {n: 0.0 for n in names}
    only_this = {n: 0 for n in names}
    only_ref = {n: 0 for n in names}
    only_a = {(a, b): 0 for a in names for b in names if a != b}

    while shots < max_shots and min(errors.values()) < max_errors:
        n = min(batch_size, max_shots - shots)
        det, obs = sampler.sample(n, separate_observables=True)
        failed = {}
        for dec in decoders:
            start = time.perf_counter()
            pred = dec.decode(det)
            seconds[dec.name] += time.perf_counter() - start
            # A shot fails if the prediction is wrong for *any* observable (we have one).
            failed[dec.name] = np.any(pred != obs, axis=1)
            errors[dec.name] += int(failed[dec.name].sum())
        for name in names:
            only_this[name] += int(np.sum(failed[name] & ~failed[reference]))
            only_ref[name] += int(np.sum(~failed[name] & failed[reference]))
        if pairs is not None:
            for a, b in only_a:
                only_a[(a, b)] += int(np.sum(failed[a] & ~failed[b]))
        shots += n

    if pairs is not None:
        pairs.clear()
        pairs.update({(a, b): (only_a[(a, b)], only_a[(b, a)]) for a, b in only_a})

    results = []
    for name in names:
        lo, hi = wilson_interval(errors[name], shots)
        results.append(
            DecoderResult(
                decoder=name,
                distance=distance,
                p=p,
                shots=shots,
                errors=errors[name],
                ler=errors[name] / shots,
                ci_low=lo,
                ci_high=hi,
                us_per_shot=1e6 * seconds[name] / shots,
                vs_ref_only_this=only_this[name],
                vs_ref_only_ref=only_ref[name],
                vs_ref_p_value=mcnemar_p_value(only_this[name], only_ref[name]),
            )
        )
    return results


def write_results_csv(path: str | Path, results: list[DecoderResult]) -> None:
    """Write results to CSV (one row per decoder per point). Creates parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(r) for r in results]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_results_csv(path: str | Path) -> list[dict]:
    """Read a results CSV back as a list of dicts with numeric fields converted."""
    ints = {"distance", "shots", "errors", "vs_ref_only_this", "vs_ref_only_ref"}
    floats = {"p", "ler", "ci_low", "ci_high", "us_per_shot", "vs_ref_p_value"}
    out = []
    with Path(path).open() as f:
        for row in csv.DictReader(f):
            for k in ints & row.keys():
                row[k] = int(row[k])
            for k in floats & row.keys():
                row[k] = float(row[k])
            out.append(row)
    return out
