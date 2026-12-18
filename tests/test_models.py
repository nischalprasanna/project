"""Tests for the detector layout, neural architectures, training loop and checkpoints."""

import numpy as np
import pytest
import torch

from neural_qec.circuits import make_memory_circuit
from neural_qec.layout import detector_layout
from neural_qec.models import CNNDecoder, MLPDecoder, build_model
from neural_qec.neural_decoder import NeuralDecoder, load_checkpoint, save_checkpoint
from neural_qec.sampling import sample_shots
from neural_qec.train import TrainConfig, lr_at, train_decoder


@pytest.mark.parametrize("d", [3, 5])
def test_layout_shape_and_types(d):
    layout = detector_layout(make_memory_circuit(d, 0.001))
    assert layout.shape == (d + 1, d + 1, d + 1)
    # Equal numbers of X and Z stabilizers: (d^2 - 1) / 2 each.
    assert (layout.type_map == 1).sum() == (layout.type_map == -1).sum() == (d * d - 1) // 2
    # Only Z detectors in the first and last time slice.
    edge = (layout.t == 0) | (layout.t == d)
    assert layout.is_z[edge].all()


def test_layout_to_grid_places_each_detector():
    layout = detector_layout(make_memory_circuit(3, 0.001))
    det = np.eye(layout.num_detectors, dtype=bool)  # shot i fires only detector i
    grid = layout.to_grid(det)
    assert grid.shape == (layout.num_detectors, 4, 4, 4)
    for i in range(layout.num_detectors):
        assert grid[i].sum() == 1
        assert grid[i, layout.t[i], layout.row[i], layout.col[i]] == 1


@pytest.mark.parametrize("d", [3, 5])
@pytest.mark.parametrize("kind", ["mlp", "cnn"])
def test_forward_shapes(d, kind):
    layout = detector_layout(make_memory_circuit(d, 0.001))
    model = build_model(kind, layout, **({"hidden": 32} if kind == "mlp" else {"channels": 8, "depth": 2, "hidden": 16}))
    det, _ = sample_shots(make_memory_circuit(d, 0.01), 7, seed=0)
    out = model(model.prepare(det))
    assert out.shape == (7, 1)
    assert torch.isfinite(out).all()


def test_lr_schedule():
    cfg = TrainConfig(steps=1000, warmup_steps=100, lr=1e-3)
    assert lr_at(0, cfg) == pytest.approx(1e-5)
    assert lr_at(99, cfg) == pytest.approx(1e-3)
    assert lr_at(999, cfg) == pytest.approx(5e-5, rel=0.05)


def test_short_training_beats_no_decoding(tmp_path):
    # A small MLP trained for a few hundred steps on d=3 should already do much better
    # than never correcting anything. Keeps the test fast while still checking that the
    # labels, loss and optimizer are wired correctly.
    layout = detector_layout(make_memory_circuit(3, 0.0))
    model = MLPDecoder(layout.num_detectors, hidden=128, depth=2)
    cfg = TrainConfig(distance=3, train_ps=(0.005,), steps=1500, batch_size=1024, warmup_steps=100,
                      val_p=0.005, val_shots=20_000, val_every=750, log_path=str(tmp_path / "log.csv"))
    model, history = train_decoder(model, cfg, verbose=False)
    assert len(history) == 2 and (tmp_path / "log.csv").exists()
    det, obs = sample_shots(make_memory_circuit(3, 0.005), 50_000, seed=99)
    ler_model = np.mean(NeuralDecoder(model, "mlp").decode(det) != obs)
    # Raw flip rate at p=0.5% is about 10%, while matching gets about 1.7%.
    assert ler_model < 0.3 * obs.mean()


@pytest.mark.parametrize("kind", ["mlp", "cnn"])
def test_checkpoint_round_trip(tmp_path, kind):
    layout = detector_layout(make_memory_circuit(3, 0.0))
    model = build_model(kind, layout, **({"hidden": 16} if kind == "mlp" else {"channels": 4, "depth": 2, "hidden": 8}))
    path = tmp_path / "m.pt"
    save_checkpoint(path, model, distance=3, extra={"note": "test"})
    loaded, ckpt = load_checkpoint(path)
    assert ckpt["extra"]["note"] == "test" and ckpt["kind"] == kind
    det, _ = sample_shots(make_memory_circuit(3, 0.01), 100, seed=0)
    with torch.no_grad():
        torch.testing.assert_close(model(model.prepare(det)), loaded(loaded.prepare(det)))


def test_neural_decoder_chunks_consistently():
    layout = detector_layout(make_memory_circuit(3, 0.0))
    model = CNNDecoder(layout, channels=4, depth=2, hidden=8)
    det, _ = sample_shots(make_memory_circuit(3, 0.02), 1000, seed=0)
    a = NeuralDecoder(model, "x", chunk=64).decode(det)
    b = NeuralDecoder(model, "x", chunk=10_000).decode(det)
    np.testing.assert_array_equal(a, b)
    assert a.dtype == bool and a.shape == (1000, 1)
