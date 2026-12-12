"""Batched exact-statevector equivalent of the archived qnn_circuit.py routes.

No PennyLane dependency. Big-endian wire ordering. Gates on different wires
commute, allowing each wire's encoding and RZ/RY/RZ gates to be fused.
"""
from __future__ import annotations

import torch
from torch import nn


def ry(angle):
    c, s = torch.cos(angle / 2), torch.sin(angle / 2)
    return torch.stack((c, -s, s, c), dim=-1).reshape(angle.shape + (2, 2)).to(
        torch.complex128 if angle.dtype == torch.float64 else torch.complex64)


def rz(angle):
    minus, plus = torch.exp(-.5j * angle), torch.exp(.5j * angle)
    zero = torch.zeros_like(minus)
    return torch.stack((minus, zero, zero, plus), dim=-1).reshape(angle.shape + (2, 2))


def apply_gate(state, gate, wire, n_qubits):
    shaped = state.reshape(len(state), 2**wire, 2, 2**(n_qubits-wire-1))
    a, b = shaped[:, :, 0, :], shaped[:, :, 1, :]
    g = gate.reshape(-1, 2, 2)
    u = g[:, 0, 0, None, None] * a + g[:, 0, 1, None, None] * b
    v = g[:, 1, 0, None, None] * a + g[:, 1, 1, None, None] * b
    return torch.stack((u, v), dim=2).reshape_as(state)


class BatchedReuploadingQNN(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        if dimension not in (5, 8):
            raise ValueError("Only the archived 5D and 8D routes are defined")
        self.n_qubits = dimension
        self.n_layers = 3 if dimension == 5 else 2
        self.theta = nn.Parameter(.01 * torch.randn(self.n_layers, dimension, 3))
        for axis in ("y", "z"):
            if dimension == 8:
                setattr(self, f"input_scale_{axis}", nn.Parameter(torch.ones(dimension)))
            else:
                self.register_buffer(f"input_scale_{axis}", torch.ones(dimension))
        readout_dim = dimension if dimension == 5 else 2 * dimension
        self.readout_weights = nn.Parameter(torch.zeros(readout_dim))
        self.readout_bias = nn.Parameter(torch.zeros(()))
        indices = torch.arange(2**dimension)
        permutation = indices.clone()
        signs = []
        for wire in range(dimension):
            control_mask = 1 << (dimension - 1 - wire)
            target_mask = 1 << (dimension - 1 - ((wire + 1) % dimension))
            mapped = torch.where((indices & control_mask) != 0, indices ^ target_mask, indices)
            permutation = permutation[mapped]
            signs.append(1 - 2 * ((indices & control_mask) != 0).float())
        if dimension == 8:
            signs += [signs[i] * signs[(i + 1) % dimension] for i in range(dimension)]
        self.register_buffer("ring_permutation", permutation)
        self.register_buffer("observable_signs", torch.stack(signs, dim=1))

    def statevector(self, phi):
        if phi.ndim != 2 or phi.shape[1] != self.n_qubits:
            raise ValueError("Input must be a batch of feature angles with n_qubits columns")
        dtype = torch.complex128 if phi.dtype == torch.float64 else torch.complex64
        state = torch.zeros((len(phi), 2**self.n_qubits), dtype=dtype, device=phi.device)
        state[:, 0] = 1
        encoded_y = ry(phi * self.input_scale_y)
        encoded_z = phi * self.input_scale_z
        for layer in range(self.n_layers):
            for wire in range(self.n_qubits):
                theta = self.theta[layer, wire]
                gate = rz(theta[2]) @ ry(theta[1]) @ rz(theta[0] + encoded_z[:, wire]) @ encoded_y[:, wire]
                state = apply_gate(state, gate, wire, self.n_qubits)
            state = state[:, self.ring_permutation]
        return state

    def observables(self, phi):
        state = self.statevector(phi)
        return (state.real.square() + state.imag.square()) @ self.observable_signs

    def forward(self, phi):
        return self.observables(phi) @ self.readout_weights + self.readout_bias


def build_model(model_id, seed):
    torch.manual_seed(seed)
    dim = int(model_id.split("_")[0][0])
    if model_id == f"{dim}d_qnn":
        return BatchedReuploadingQNN(dim)
    if model_id == f"{dim}d_mlp":
        h1, h2 = (32, 16) if dim == 5 else (48, 24)
        return nn.Sequential(nn.Linear(dim, h1), nn.ReLU(), nn.Linear(h1, h2),
                             nn.ReLU(), nn.Linear(h2, 1), nn.Flatten(0, 1))
    raise ValueError(model_id)
