"""Parameter- and readout-matched phase / Schmidt encoding ablations.

This is a new controlled benchmark, not a reconstruction of the archived
Table 6 checkpoints. Both encoders receive exactly the same normalized
spectrum. Re-uploading the Schmidt unitary never resets the quantum state.
"""

from __future__ import annotations

import math

from .qnn_torch import (
    Ry, Rz, apply_cnot, apply_single_qubit_gate, require_torch, zero_state,
)

require_torch()
import torch
from torch import nn


READOUT_LABELS = (
    "ZI", "IZ", "ZZ", "XI", "YI", "IX", "IY", "XX", "YY",
    "(XY+YX)/2", "(XZ+ZX)/2", "(YZ+ZY)/2",
)


def readout_operators(count: int):
    """Nested readouts: the first three observables are shared by both budgets."""
    identity = torch.eye(2, dtype=torch.complex64)
    matrices = {
        "I": identity,
        "X": torch.tensor([[0, 1], [1, 0]], dtype=torch.complex64),
        "Y": torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex64),
        "Z": torch.tensor([[1, 0], [0, -1]], dtype=torch.complex64),
    }
    def product(label):
        return torch.kron(matrices[label[0]], matrices[label[1]])
    operators = [product(label) for label in READOUT_LABELS[:9]]
    operators += [0.5 * (product(a + b) + product(b + a)) for a, b in ("XY", "XZ", "YZ")]
    return torch.stack(operators[:count])


class MatchedSpectrumQNN(nn.Module):
    """Two qubits, two layers, 12 circuit angles, and 4 or 13 head parameters.

    ``phase`` applies Ry(pi*mu_j) then Rz(pi*mu_j) on each qubit.
    ``schmidt`` applies Ry(2*atan2(sqrt(mu2),sqrt(mu1))) on q0 and CNOT(0,1).
    Acting on |00>, the latter prepares sqrt(mu1)|00> + sqrt(mu2)|11>.
    The angle map is deterministic, bounded and not clipped or fitted.
    """

    def __init__(self, encoding: str, parameters: int, upload: str, seed: int = 0):
        super().__init__()
        if encoding not in ("phase", "schmidt"):
            raise ValueError("encoding must be phase or schmidt")
        if parameters not in (16, 25):
            raise ValueError("parameters must be 16 or 25")
        if upload not in ("once", "each_layer"):
            raise ValueError("upload must be once or each_layer")
        self.encoding = encoding
        self.parameter_budget = parameters
        self.upload = upload
        self.n_layers = 2
        self.readout_count = parameters - 13
        # Explicit generator ensures paired encoders and upload schedules have
        # identical initial circuit/head parameters, independent of call order.
        generator = torch.Generator().manual_seed(seed)
        self.theta = nn.Parameter(0.05 * torch.randn(2, 2, 3, generator=generator))
        full_weights = 0.05 * torch.randn(12, generator=generator)
        self.head_weight = nn.Parameter(full_weights[:self.readout_count].clone())
        self.head_bias = nn.Parameter(torch.zeros(()))
        self.register_buffer("operators", readout_operators(self.readout_count))

    def encode(self, state, mu):
        if self.encoding == "phase":
            for qubit in range(2):
                phi = math.pi * mu[:, qubit]
                state = apply_single_qubit_gate(state, Ry(phi), qubit, 2)
                state = apply_single_qubit_gate(state, Rz(phi), qubit, 2)
            return state
        angle = 2.0 * torch.atan2(torch.sqrt(mu[:, 1]), torch.sqrt(mu[:, 0]))
        state = apply_single_qubit_gate(state, Ry(angle), 0, 2)
        return apply_cnot(state, 0, 1, 2)

    def statevector(self, mu):
        if mu.ndim != 2 or mu.shape[1] != 2:
            raise ValueError("Expected a batch of normalized [mu1, mu2] pairs")
        mu = mu.to(dtype=torch.float32)
        state = zero_state(len(mu), 2, mu.device)
        for layer in range(2):
            if layer == 0 or self.upload == "each_layer":
                state = self.encode(state, mu)
            for qubit in range(2):
                a, b, c = self.theta[layer, qubit]
                state = apply_single_qubit_gate(state, Rz(a), qubit, 2)
                state = apply_single_qubit_gate(state, Ry(b), qubit, 2)
                state = apply_single_qubit_gate(state, Rz(c), qubit, 2)
            state = apply_cnot(state, 0, 1, 2)
        return state

    def observables(self, mu):
        state = self.statevector(mu)
        return torch.einsum("bi,kij,bj->bk", state.conj(), self.operators, state).real

    def forward(self, mu):
        return self.observables(mu) @ self.head_weight + self.head_bias

    def resource_counts(self):
        uploads = 1 if self.upload == "once" else 2
        return {
            "qubits": 2,
            "variational_layers": 2,
            "circuit_parameters": 12,
            "head_parameters": self.readout_count + 1,
            "total_parameters": sum(p.numel() for p in self.parameters()),
            "readout_observables": self.readout_count,
            "encoding_applications": uploads,
            "single_qubit_gates": 12 + uploads * (4 if self.encoding == "phase" else 1),
            "cnot_gates": 2 + (uploads if self.encoding == "schmidt" else 0),
            "readout_labels": list(READOUT_LABELS[:self.readout_count]),
        }
