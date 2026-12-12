"""Multiscale PSDs and independent, vectorized two-register PSQR classifiers."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
import torch
from torch import nn

# Nested scales in pixels. The first pair reproduces the frozen dataset.
SCALES = (0., 1., .5, 2., .75, 1.25, 1.5, 2.5)
DIMS = (2, 4, 8, 16)


def tensors(patches):
    """Per-patch Gram matrices, with unweighted spatial integration like qcd_data."""
    gradients = []
    patches = np.asarray(patches, dtype=np.float64)
    for sigma in SCALES:
        smooth = ndimage.gaussian_filter(patches, (0, sigma, sigma), mode="reflect") if sigma else patches
        gy, gx = np.gradient(smooth, axis=(1, 2))
        gradients.extend([gx, gy])
    g = np.stack(gradients, axis=-1).reshape(len(patches), -1, len(gradients))
    return g.transpose(0, 2, 1) @ g


def describe(gram, d):
    """Return normalized spectra, canonical purifications, and invariant side inputs."""
    if d not in DIMS or gram.shape[-1] < d:
        raise ValueError("Expected a supported dimension within the Gram matrix")
    # Mean rather than sum across scales avoids multiplying S by adding copies.
    a = gram[:, :d, :d] / (d // 2)
    values, basis = np.linalg.eigh(a)
    if values.min() < -1e-8:
        raise ValueError("Non-PSD input")
    values = values[:, ::-1].clip(min=0)
    basis = basis[:, :, ::-1]
    s = values.sum(1)
    valid = s > 1e-8
    mu = values / np.where(valid, s, 1.)[:, None]
    mu[~valid] = np.eye(d)[0]
    root = (basis * np.sqrt(mu[:, None, :])) @ basis.transpose(0, 2, 1)
    root[~valid] = np.diag(np.eye(d)[0])
    eta = (d / (d - 1) * (1 - (mu**2).sum(1))).clip(0., 1.)
    side = np.column_stack((np.log1p(s), eta))
    rho = root @ root.transpose(0, 2, 1)
    np.testing.assert_allclose(rho[valid] * s[valid, None, None], a[valid], atol=1e-9)
    np.testing.assert_allclose((root**2).sum((1, 2)), 1., atol=1e-9)
    i, j = np.triu_indices(d)
    return {k: v.astype(np.float32) for k, v in dict(
        mu=mu, root=root, side=side, upper=rho[:, i, j]).items()}


def q_input(name, desc, single):
    """Flatten the real input amplitudes and append log-energy and balance."""
    n, d = desc["mu"].shape
    info = single if name.startswith("single_") else desc
    state = np.zeros((n, d, d), np.float32)
    r = info["mu"].shape[1]
    if name == "side_only":
        state[:, 0, 0] = 1.
    elif name in ("spectral", "single_spectral"):
        idx = np.arange(r)
        state[:, idx, idx] = np.sqrt(info["mu"])
    elif name in ("full", "single_full"):
        state[:, :r, :r] = info["root"]
    else:
        raise ValueError(name)
    return np.column_stack((state.reshape(n, -1), info["side"]))


def mlp_input(name, desc):
    return np.column_stack((desc["mu" if name == "mlp_spectral" else "upper"], desc["side"]))


def readout_indices(d):
    """Interleaved CNOT chain A0->B0->A1->B1...; Z, paired ZZ and XX."""
    k = d.bit_length() - 1
    indices = torch.arange(d*d)
    masks = 1 << torch.arange(2*k - 1, -1, -1)
    chain = masks.view(2, k).T.flatten()
    target = indices.clone()
    for a, b in zip(chain, chain[1:]):
        target ^= ((target & a) != 0).long() * b
    signs = 1 - 2 * ((indices[:, None] & masks) != 0).float()
    zz = signs[:, :k] * signs[:, k:]
    flips = indices[:, None] ^ (masks[:k] | masks[k:])
    return target.argsort(), torch.cat([signs, zz], dim=1), flips


def local_gates(angles, upload):
    """Batched V E = Rz(c) Ry(b) Rz(a) Ry(eta') Rz(logS')."""
    a, b, c = (angles[:, None] * .5).unbind(-1)
    z, y = (upload * .5).unbind(-1)
    v00 = b.cos() * torch.exp(-1j * (a+c))
    v01 = -b.sin() * torch.exp(1j * (a-c))
    phase = torch.exp(-1j*z)
    p = (v00*y.cos() + v01*y.sin()) * phase
    q = (-v00*y.sin() + v01*y.cos()) * phase.conj()
    return torch.stack([p, q, -q.conj(), p.conj()], -1).unflatten(-1, (2, 2))


def register_unitaries(gates):
    """Kronecker product over local gates within each register."""
    u = gates[..., 0, :, :]
    for g in gates.unbind(-3)[1:]:
        u = (u[..., :, None, :, None] * g[..., None, :, None, :]).flatten(-4, -3).flatten(-2)
    return u


class QuantumBank(nn.Module):
    """Axis 0 indexes independent models. No gradient or parameter sharing."""
    def __init__(self, d, seeds):
        super().__init__()
        self.d = d
        k = d.bit_length() - 1
        self.q = 2*k
        perm, signs, flips = readout_indices(d)
        for name, value in zip(("perm", "signs", "flips"), (perm, signs, flips)):
            self.register_buffer(name, value)
        rngs = [torch.Generator().manual_seed(s) for s in seeds]
        self.angles = nn.Parameter(torch.stack([.05*torch.randn(2, self.q, 3, generator=g) for g in rngs]))
        self.scales = nn.Parameter(torch.ones(len(seeds), 2, self.q, 2))
        self.head = nn.Parameter(torch.stack([.05*torch.randn(4*k, generator=g) for g in rngs]))
        self.bias = nn.Parameter(torch.zeros(len(seeds), 1))

    def statevector(self, x):
        state = x[..., :-2].to(torch.complex64)
        for layer in range(2):
            upload = self.scales[:, None, layer] * x[..., None, -2:]
            gates = local_gates(self.angles[:, layer], upload)
            a, b = register_unitaries(gates.unflatten(2, (2, self.q//2))).unbind(2)
            matrix = a @ state.unflatten(-1, (self.d, self.d)) @ b.transpose(-2, -1)
            state = matrix.flatten(-2).index_select(-1, self.perm)
        return state

    def forward(self, x):
        state = self.statevector(x)
        probs = state.real.square() + state.imag.square()
        diag = probs @ self.signs
        xx = (state.conj().unsqueeze(-1) * state[..., self.flips]).real.sum(-2)
        return (torch.cat((diag, xx), -1) * self.head[:, None]).sum(-1) + self.bias


class MLPBank(nn.Module):
    def __init__(self, inputs, seeds):
        super().__init__()
        # Four hidden units give 25 parameters for the 2D spectral reference.
        rngs = [torch.Generator().manual_seed(s) for s in seeds]
        self.first = nn.Parameter(torch.stack([torch.randn(inputs, 4, generator=g)/inputs**.5 for g in rngs]))
        self.offset = nn.Parameter(torch.zeros(len(seeds), 1, 4))
        self.last = nn.Parameter(torch.stack([torch.randn(4, generator=g)*.5 for g in rngs]))
        self.bias = nn.Parameter(torch.zeros(len(seeds), 1))

    def forward(self, x):
        hidden = torch.tanh(x @ self.first + self.offset)
        return (hidden * self.last[:, None]).sum(-1) + self.bias
