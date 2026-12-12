"""Independent preparation, circuit, and data checks for the multiscale experiment."""
from functools import reduce
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import run_multiscale_psqr as run
from multiscale_psqr import DIMS, QuantumBank, describe, tensors, q_input
from qcd_data.synthetic import extract_patches


def test_patches_and_splits():
    args = run.parse_args([])
    splits, images, *_ = run.load_dataset(args.data, False)
    for key in splits:
        s = splits[key]
        patches = run.patches_for(images, s)
        run.check_spectrum(tensors(patches), s)
        i = s["ids"][0]
        idx = s["ids"] == i
        np.testing.assert_array_equal(patches[idx], extract_patches(images[i], s["centers"][idx], 9))
        for other in splits:
            if other != key:
                assert not set(s["ids"]) & set(splits[other]["ids"])
    test = splits["test"]
    a = run.patches_for(images, test, "gaussian_0.04", 123)
    np.testing.assert_array_equal(a, run.patches_for(images, test, "gaussian_0.04", 123))
    assert not np.array_equal(a, run.patches_for(images, test, "gaussian_0.04", 124))


@pytest.mark.parametrize("d", DIMS)
def test_preparation(d):
    rng = np.random.default_rng(7)
    blocks = rng.normal(size=(4, d, d))
    blocks[0] = 0.
    blocks[1] = np.eye(d)
    g = blocks @ blocks.transpose(0, 2, 1)
    desc, base = describe(g, d), describe(g, 2)
    assert desc["side"][1, 1] == pytest.approx(1)
    assert desc["side"][0, 1] == 0
    if d == 2:
        np.testing.assert_allclose(desc["side"][:, 1], 4*np.prod(desc["mu"], 1), atol=1e-6)
    for branch in run.groups(d)[0]:
        data = q_input(branch, desc, base)
        amp = data[:, :-2].reshape(-1, d, d)
        rho = amp @ amp.transpose(0, 2, 1)
        np.testing.assert_allclose(np.trace(rho, axis1=1, axis2=2), 1., atol=1e-6)
        assert amp[0, 0, 0] == 1.
        if branch == "full":
            norm = g[1:] / np.trace(g[1:], axis1=1, axis2=2)[:, None, None]
            np.testing.assert_allclose(rho[1:], norm, atol=1e-6)
        if branch == "spectral":
            np.testing.assert_allclose(rho, np.stack([np.diag(v) for v in desc["mu"]]), atol=1e-6)
        if branch.startswith("single"):
            np.testing.assert_allclose(data[:, -2:], base["side"])
            assert not np.any(amp[:, 2:]) and not np.any(amp[:, :, 2:])


def test_distinct_basis_same_spectrum():
    desc = describe(np.stack([np.diag([3., 1.]), np.diag([1., 3.])]), 2)
    a, b = q_input("spectral", desc, desc)
    np.testing.assert_array_equal(a, b)
    a, b = q_input("full", desc, desc)
    assert not np.allclose(a, b)


def rz(t):
    return np.diag(np.exp(1j * np.array([-.5, .5]) * t))


def ry(t):
    c, s = np.cos(t/2), np.sin(t/2)
    return np.array([[c, -s], [s, c]])


@pytest.mark.parametrize("d", DIMS)
def test_circuit_against_explicit_matrix(d):
    rng = np.random.default_rng(17)
    qnn = QuantumBank(d, [12, 27])
    with torch.no_grad():
        qnn.scales.copy_(torch.tensor(rng.normal(size=qnn.scales.shape)))
    x = torch.tensor(rng.normal(size=(2, 3, d*d+2)), dtype=torch.float32)
    x[:, :, :-2] /= x[:, :, :-2].norm(dim=-1, keepdim=True)
    out = qnn(x)
    out[0].sum().backward()
    for p in qnn.parameters():
        assert p.grad.isfinite().all() and p.grad[1].abs().max() == 0
    state = x[0, 0, :-2].numpy()
    q, k = qnn.q, qnn.q//2
    assert sum(p.numel() for p in qnn.parameters()) == 2*(12*q + 1)
    for layer in range(2):
        gates = []
        for i in range(q):
            a, b, c = qnn.angles[0, layer, i].detach().numpy()
            z, y = qnn.scales[0, layer, i].detach().numpy() * x[0, 0, -2:].numpy()
            gates.append(rz(c) @ ry(b) @ rz(a) @ ry(y) @ rz(z))
        state = reduce(np.kron, gates) @ state
        order = [j for i in range(k) for j in (i, i+k)]
        for control, target in zip(order, order[1:]):
            bits = state.reshape([2]*q).swapaxes(0, control).copy()
            bits[1] = np.flip(bits[1], axis=(control if target == 0 else target)-1)
            state = bits.swapaxes(0, control).ravel()
    np.testing.assert_allclose(qnn.statevector(x)[0, 0].detach().numpy(), state, atol=1e-6)
    obs = []
    for op, pairs in [(np.diag([1., -1.]), [[i] for i in range(q)]),
                      (np.diag([1., -1.]), [[i, i+k] for i in range(k)]),
                      (np.array([[0., 1.], [1., 0.]]), [[i, i+k] for i in range(k)])]:
        for pair in pairs:
            matrix = reduce(np.kron, [op if i in pair else np.eye(2) for i in range(q)])
            obs.append(np.vdot(state, matrix @ state).real)
    assert out[0, 0].item() == pytest.approx(obs @ qnn.head[0].detach().numpy(), abs=1e-6)
