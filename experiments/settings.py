"""Settings shared by every experiment script, kept in one place so all figures agree.

Seed policy (so test shots are never seen during training or model selection):

* training batches: seeds 1, 2, ... (``TrainConfig.seed``)
* validation set (checkpoint selection): seed 10_000 (``TrainConfig.val_seed``)
* test shots in the figures: ``test_seed(distance, p)``, which is always >= 1_000_000
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"

#: Physical error rates swept in every figure (0.1% to 1%).
P_SWEEP = [0.001, 0.0015, 0.002, 0.003, 0.004, 0.005, 0.007, 0.01]

#: Distances for the matching-only threshold plot (cheap, so we include d=7 too).
MATCHING_DISTANCES = [3, 5, 7]

#: Stop sampling a point once every decoder has made this many logical errors...
MAX_ERRORS = 300
#: ...or once this many shots have been decoded, whichever comes first.
MAX_SHOTS = {3: 20_000_000, 5: 10_000_000, 7: 10_000_000}

#: Shots per batch inside the evaluation loop.
EVAL_BATCH = 200_000


def test_seed(distance: int, p: float) -> int:
    """Deterministic, distinct test seed for each (distance, p) point."""
    return 1_000_000 + 1000 * distance + round(p * 1e5)


def checkpoint_path(kind: str, distance: int) -> Path:
    return CHECKPOINTS / f"{kind}_d{distance}.pt"


# ---------------------------------------------------------------------------
# Miscalibrated-noise experiment (fig6_miscalibrated.py, device_noise_sweep.py,
# train_device_decoder.py). See src/neural_qec/noise.py and LEARNING.md section 8.6.
# ---------------------------------------------------------------------------

#: Spread of per-qubit error rates on the simulated device (log-normal sigma).
DEVICE_SIGMA = 0.5
#: Seed that fixes which qubits are good and bad. Chosen before any result was seen.
DEVICE_SEED = 1
#: Device shots per p used to recalibrate matching's edge weights (p_ij method).
CAL_SHOTS = 2_000_000


def calibration_seed(distance: int, p: float) -> int:
    """Seeds for the shots matching is recalibrated on (disjoint from training and test)."""
    return 2_000_000 + 1000 * distance + round(p * 1e5)


def device_test_seed(distance: int, p: float) -> int:
    """Seeds for held-out device test shots (disjoint from training, calibration and the uniform tests)."""
    return 3_000_000 + 1000 * distance + round(p * 1e5)


def device_checkpoint_path(kind: str, distance: int) -> Path:
    return CHECKPOINTS / f"{kind}_d{distance}_device.pt"


# ---------------------------------------------------------------------------
# Fluctuating-defect experiment (fig7_defects.py, train_defect_decoder.py).
# See src/neural_qec/defects.py and LEARNING.md section 8.7.
# Fixed here before any defect result was computed.
# ---------------------------------------------------------------------------

#: Probability that a shot has a defective qubit.
DEFECT_PROB = 0.5
#: Error-rate multiplier of the defective qubit in that shot.
DEFECT_STRENGTH = 10.0


def defect_checkpoint_path(kind: str, distance: int) -> Path:
    return CHECKPOINTS / f"{kind}_d{distance}_defect.pt"


def defect_calibration_seed(distance: int, p: float) -> int:
    """Seeds for the defect-mixture shots matching is recalibrated on."""
    return 4_000_000 + 1000 * distance + round(p * 1e5)


def defect_test_seed(distance: int, p: float) -> int:
    """Seeds for held-out defect-mixture test shots."""
    return 5_000_000 + 1000 * distance + round(p * 1e5)
