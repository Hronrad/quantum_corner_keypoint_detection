from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from qnn_5d8d_torch import build_model
import run_5d8d_saltpepper_noise_aware as experiment


def numpy_gate(angle, axis):
    if axis == "y":
        c, s = np.cos(angle/2), np.sin(angle/2)
        return np.array([[c, -s], [s, c]], complex)
    return np.diag(np.exp(np.array([-.5j, .5j])*angle))


def dense_reference(model, phi):
    """Independent literal gate order from the archived PennyLane source."""
    n = model.n_qubits
    theta = model.theta.detach().numpy()
    scale_y, scale_z = model.input_scale_y.detach().numpy(), model.input_scale_z.detach().numpy()
    state = np.zeros(2**n, complex)
    state[0] = 1

    def apply(angle, axis, wire, state):
        gate = np.kron(np.eye(2**wire), np.kron(numpy_gate(angle, axis), np.eye(2**(n-wire-1))))
        return gate @ state

    for layer in range(model.n_layers):
        for wire in range(n):
            state = apply(phi[wire]*scale_y[wire], "y", wire, state)
            state = apply(phi[wire]*scale_z[wire], "z", wire, state)
        for wire in range(n):
            for angle, axis in zip(theta[layer, wire], ("z", "y", "z")):
                state = apply(angle, axis, wire, state)
        for control in range(n):
            target = (control+1) % n
            updated = np.empty_like(state)
            for index in range(2**n):
                dest = index ^ (1 << (n-1-target)) if index & (1 << (n-1-control)) else index
                updated[dest] = state[index]
            state = updated
    probabilities = np.abs(state)**2
    signs = np.array([[1 if not (index & (1 << (n-1-wire))) else -1 for wire in range(n)] for index in range(2**n)])
    obs = probabilities @ signs
    if n == 8:
        obs = np.r_[obs, probabilities @ (signs * np.roll(signs, -1, axis=1))]
    return state, obs


@pytest.mark.parametrize("dim", [5, 8])
def test_fused_circuit_matches_independent_dense_reference(dim):
    torch.set_num_threads(1)
    model = build_model(f"{dim}d_qnn", 17).double()
    with torch.no_grad():
        model.theta.copy_(torch.randn_like(model.theta)*.7)
        if dim == 8:
            model.input_scale_y.copy_(torch.linspace(.4, 1.7, dim))
            model.input_scale_z.copy_(torch.linspace(-.2, 1.3, dim))
    phi = torch.tensor(np.random.default_rng(39).uniform(-3.14, 3.14, (2, dim)), dtype=torch.float64)
    states = model.statevector(phi).detach().numpy()
    observations = model.observables(phi).detach().numpy()
    for i in range(len(phi)):
        state, obs = dense_reference(model, phi[i].numpy())
        np.testing.assert_allclose(states[i], state, atol=2e-14, rtol=1e-12)
        np.testing.assert_allclose(observations[i], obs, atol=2e-14, rtol=1e-12)
    np.testing.assert_allclose(np.sum(np.abs(states)**2, axis=1), 1., atol=1e-13)


@pytest.mark.parametrize("dim", [5, 8])
def test_gradients_match_finite_differences(dim):
    model = build_model(f"{dim}d_qnn", 29).double()
    with torch.no_grad():
        model.readout_weights.copy_(torch.linspace(-.4, .6, len(model.readout_weights)))
    x = torch.linspace(-2., 2., dim, dtype=torch.float64)[None].requires_grad_()
    model(x).sum().backward()
    choices = [(model.theta, (0, 1, 1)), (model.readout_weights, (2,)), (x, (0, 2))]
    if dim == 8:
        choices.append((model.input_scale_y, (2,)))
    for parameter, index in choices:
        actual = parameter.grad[index].item()
        old = parameter[index].item()
        eps = 1e-5
        with torch.no_grad():
            parameter[index] = old+eps
            high = model(x).item()
            parameter[index] = old-eps
            low = model(x).item()
            parameter[index] = old
        assert actual == pytest.approx((high-low)/(2*eps), abs=1e-8, rel=2e-5)


@pytest.mark.parametrize("name,count", [("5d_qnn",51),("8d_qnn",81),("5d_mlp",737),("8d_mlp",1633)])
def test_model_shapes_parameters_and_initialization(name, count):
    first, second = build_model(name, 17), build_model(name, 17)
    assert sum(p.numel() for p in first.parameters()) == count
    assert first(torch.zeros(3, int(name[0]))).shape == (3,)
    for a, b in zip(first.parameters(), second.parameters()):
        assert torch.equal(a, b)


def test_data_alignment_and_train_only_normalization():
    data, _, _, normalizer = experiment.load_dataset(experiment.ALIGNED_DATA)
    with np.load(experiment.ALIGNED_DATA.with_name("feature_dataset_5d.npz"), allow_pickle=False) as five:
        for split in ("train", "val", "test"):
            np.testing.assert_array_equal(data[split]["labels"], five[f"y_{split}"])
            np.testing.assert_array_equal(data[split]["ids"], five[f"{split}_image_ids"])
            np.testing.assert_allclose(data[split]["features"][:, experiment.FIVE_COLUMNS], five[f"X_{split}"])
    np.testing.assert_allclose(normalizer["mean"], data["train"]["features"].astype(float).mean(0))
    raw = data["test"]["features"]
    qnn = experiment.transform(raw, "5d_qnn", normalizer)
    mlp = experiment.transform(raw, "5d_mlp", normalizer)
    np.testing.assert_allclose(qnn, np.clip(mlp, -3, 3)*np.pi/3, atol=4e-7)


def test_validation_weighting_and_schedule():
    model = torch.nn.Sequential(torch.nn.Linear(5, 1), torch.nn.Flatten(0, 1))
    labels = np.array([0, 1, 0])
    bank = np.arange(45, dtype=np.float32).reshape(3, 3, 5)/45
    _, clean, _, mixed, mixed_y = experiment.validation_scores(model, bank, labels)
    assert len(mixed) == 12
    np.testing.assert_array_equal(mixed[:6], np.tile(clean, 2))
    np.testing.assert_array_equal(mixed_y, np.tile(labels, 4))
    schedule, _, _ = experiment.training_schedule(np.array([2, 2, 3, 3]), 17, 60, 25)
    np.testing.assert_array_equal(schedule[:, 0], schedule[:, 1])
    np.testing.assert_array_equal(schedule[:, 2], schedule[:, 3])
    assert 0 <= schedule.min() and schedule.max() < 25


def test_protocol_and_metric_ties():
    args = experiment.parse_args([])
    assert args.epochs == 60 and args.training_seeds == [17, 29, 41, 53, 67]
    assert max(args.train_probabilities) == .1 and max(args.test_probabilities) == .2
    assert experiment.average_precision_score(np.array([0,1,0,1]), np.ones(4)) == .5
    threshold, f1 = experiment.select_threshold(np.array([0,1,0,1]), np.ones(4))
    assert threshold == 1 and f1 == pytest.approx(2/3)
