from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
from qpp_corner.matched_encoding import MatchedSpectrumQNN
from qpp_corner.qnn_torch import DataReuploadingQNN2, SchmidtQPPQNN2, zero_state


@pytest.mark.parametrize("encoding", ["phase", "schmidt"])
@pytest.mark.parametrize("budget", [16, 25])
@pytest.mark.parametrize("upload", ["once", "each_layer"])
def test_matched_counts_normalization_and_gradients(encoding, budget, upload):
    model = MatchedSpectrumQNN(encoding, budget, upload, seed=17)
    mu = torch.tensor([[1., 0.], [.5, .5], [.8, .2], [.6, .4]])
    assert sum(p.numel() for p in model.parameters()) == budget
    state = model.statevector(mu)
    torch.testing.assert_close((state.conj() * state).real.sum(1), torch.ones(4))
    obs = model.observables(mu)
    assert obs.shape == (4, budget - 13)
    assert obs.abs().max() <= 1.00001
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(mu), torch.tensor([0., 1., 1., 0.]))
    loss.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    assert model.theta.grad.abs().max() > 1e-7
    assert model.resource_counts()["total_parameters"] == budget


def test_schmidt_unitary_prepares_expected_state():
    model = MatchedSpectrumQNN("schmidt", 16, "once")
    mu = torch.tensor([[.75, .25], [.5, .5], [1., 0.]])
    state = model.encode(zero_state(3, 2, mu.device), mu)
    expected = torch.zeros(3, 4, dtype=torch.complex64)
    expected[:, 0] = torch.sqrt(mu[:, 0])
    expected[:, 3] = torch.sqrt(mu[:, 1])
    torch.testing.assert_close(state, expected, atol=1e-7, rtol=1e-6)


def test_paired_initialization_and_nested_readouts():
    models = [MatchedSpectrumQNN(e, p, u, seed=41)
              for e in ("phase", "schmidt") for p in (16, 25) for u in ("once", "each_layer")]
    for model in models:
        torch.testing.assert_close(model.theta, models[0].theta, rtol=0, atol=0)
        torch.testing.assert_close(model.head_weight[:3], models[0].head_weight, rtol=0, atol=0)
        torch.testing.assert_close(model.operators[:3], models[0].operators, rtol=0, atol=0)


def test_phase_reupload_matches_existing_gate_sequence():
    mu = torch.tensor([[.8, .2], [.5, .5], [1., 0.]])
    model = MatchedSpectrumQNN("phase", 16, "each_layer", seed=53)
    existing = DataReuploadingQNN2(n_layers=2)
    with torch.no_grad():
        existing.theta.copy_(model.theta)
    torch.testing.assert_close(model.statevector(mu), existing.statevector(math.pi * mu))


def test_schmidt_once_matches_existing_state_preparation():
    mu = torch.tensor([[.8, .2], [.5, .5], [1., 0.]])
    model = MatchedSpectrumQNN("schmidt", 25, "once", seed=53)
    existing = SchmidtQPPQNN2(n_layers=2)
    with torch.no_grad():
        existing.theta.copy_(model.theta)
    torch.testing.assert_close(model.statevector(mu), existing.statevector(mu), atol=2e-7, rtol=1e-5)


@pytest.mark.parametrize("encoding", ["phase", "schmidt"])
def test_reupload_does_not_reset_the_state(encoding):
    mu = torch.tensor([[.75, .25], [.62, .38]])
    once = MatchedSpectrumQNN(encoding, 16, "once", seed=19)
    repeated = MatchedSpectrumQNN(encoding, 16, "each_layer", seed=19)
    assert not torch.allclose(once.statevector(mu), repeated.statevector(mu))
