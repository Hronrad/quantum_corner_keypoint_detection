"""Draw a vector-native Schmidt-QPP circuit in the visual style of Figure 3.

This depicts the CURRENT SchmidtQPPQNN2(n_layers=2) implementation, not an
asserted reconstruction of the archived Figure 6 / Table 6 checkpoint.  The
statevector implementation's direct Schmidt initialization is expanded into
an exactly equivalent Ry(2 alpha), CNOT(0 -> 1) preparation circuit.  There is
one preparation, two variational layers, and twelve readout observables.

No input image is modified.  PNG and SVG are rendered from the same geometry.
No random experiment is performed; --verify uses a fixed test seed.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
BLUE = "#2463b1"
BLUE_FILL = "#e7f0fc"
PURPLE = "#8150b5"
PURPLE_FILL = "#eee3f6"
GREEN = "#168344"
GREEN_FILL = "#e9f5ed"
INK = "#17212f"
NAVY = "#153469"
GRAY = "#607083"
Y0, Y1 = 6.05, 4.15
LAYER_X = ((6.0, 7.55, 9.1, 10.45), (12.05, 13.6, 15.15, 16.5))


def text(ax, x, y, label, size=17, color=INK, weight="normal", ha="center"):
    return ax.text(x, y, label, fontsize=size, color=color, fontweight=weight,
                   ha=ha, va="center", zorder=7)


def box(ax, x, y, w, h, face, edge, *, radius=0.10):
    patch = FancyBboxPatch((x, y), w, h,
                          boxstyle=f"round,pad=0,rounding_size={radius}",
                          facecolor=face, edgecolor=edge, linewidth=1.6, zorder=4)
    ax.add_patch(patch)
    return patch


def gate(ax, x, y, label, *, encoding=False):
    box(ax, x - 0.66, y - 0.38, 1.32, 0.76,
        BLUE_FILL if encoding else PURPLE_FILL,
        BLUE if encoding else PURPLE, radius=0.07)
    text(ax, x, y, label, 17.5)


def cnot(ax, x, *, encoding=False):
    color = BLUE if encoding else INK
    ax.plot([x, x], [Y1, Y0], color=color, lw=1.8, zorder=5)
    ax.add_patch(Circle((x, Y0), 0.085, color=color, zorder=6))
    ax.add_patch(Circle((x, Y1), 0.16, facecolor="white", edgecolor=color,
                        linewidth=1.8, zorder=6))
    ax.plot([x - 0.16, x + 0.16], [Y1, Y1], color=color, lw=1.8, zorder=7)
    ax.plot([x, x], [Y1 - 0.16, Y1 + 0.16], color=color, lw=1.8, zorder=7)


def bracket(ax, x0, x1, y, label, *, top=False, color=NAVY, size=17, dashed=False):
    tip = -0.12 if top else 0.12
    ax.plot([x0, x0, x1, x1], [y + tip, y, y, y + tip], color=color,
            lw=1.35, linestyle=(0, (4, 3)) if dashed else "solid", zorder=3)
    text(ax, (x0 + x1) / 2, y + (0.32 if top else -0.34), label, size, color)


def arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>",
                                 mutation_scale=18, linewidth=1.6,
                                 color=GREEN, zorder=5))


def verify_circuit():
    """Numerically check the drawn gates, readouts, and parameter accounting."""
    sys.path.insert(0, str(ROOT / "qpp_corner_qnn_github_package" / "src"))
    import torch
    from qpp_corner.qnn_torch import (
        SchmidtQPPQNN2, Ry, Rz, apply_cnot, apply_single_qubit_gate, zero_state,
    )

    torch.manual_seed(1729)
    model = SchmidtQPPQNN2(n_layers=2)
    spectrum = torch.tensor([[4., 1.], [1., 1.], [1., 0.], [3., 2.], [0., 0.]])
    total = spectrum.sum(1, keepdim=True)
    mu = spectrum / total.clamp_min(1e-8)
    mu[total.squeeze(1) <= 1e-8] = torch.tensor([1., 0.])
    alpha = torch.atan2(torch.sqrt(mu[:, 1]), torch.sqrt(mu[:, 0]))
    state = zero_state(len(spectrum), 2, spectrum.device)
    state = apply_single_qubit_gate(state, Ry(2 * alpha), 0, 2)
    state = apply_cnot(state, 0, 1, 2)
    torch.testing.assert_close(state, model.prepared_state(spectrum), atol=1e-7, rtol=1e-6)
    for layer in range(2):
        for q in range(2):
            for index, rotation in enumerate((Rz, Ry, Rz)):
                state = apply_single_qubit_gate(state, rotation(model.theta[layer, q, index]), q, 2)
        state = apply_cnot(state, 0, 1, 2)
    torch.testing.assert_close(state, model.statevector(spectrum), atol=2e-7, rtol=1e-5)
    values = torch.einsum("bi,kij,bj->bk", state.conj(), model.observable_operators, state).real
    torch.testing.assert_close(values, model.observables(spectrum), atol=5e-7, rtol=1e-5)
    assert model.theta.numel() == 12
    assert model.head.weight.numel() + model.head.bias.numel() == 13
    assert sum(p.numel() for p in model.parameters()) == 25
    assert model.observable_operators.shape == (12, 4, 4)
    print("Verified: Schmidt preparation, both layers, 12 observables, and 25 parameters.")


def draw(output_dir: Path, dpi: int, replace: bool):
    stem = output_dir / "schmidt_qpp_circuit_diagram"
    targets = [stem.with_suffix(extension) for extension in (".png", ".svg")]
    if not replace and any(path.exists() for path in targets):
        raise FileExistsError("An output already exists; use --replace to regenerate these two diagrams.")
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "stix",
        "svg.fonttype": "path", "svg.hashsalt": "schmidt-qpp-figure3-style-v1",
        "axes.unicode_minus": False,
    })
    fig = plt.figure(figsize=(24.8, 9.5), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 24.8), ylim=(0, 9.5), aspect="equal")
    ax.axis("off")

    text(ax, 12.4, 8.96, "Schmidt-QPP Two-Qubit QNN Circuit", 30, "#101820", "bold")
    text(ax, 12.4, 8.43, "Single Schmidt preparation  |  Two variational layers  |  25-parameter implementation", 16, GRAY)

    text(ax, 3.1, 7.69, "Schmidt encoding", 20, NAVY, "bold")
    text(ax, 8.0, 7.69, "Layer 1", 20, NAVY, "bold")
    text(ax, 14.0, 7.69, "Layer 2", 20, NAVY, "bold")
    bracket(ax, 1.86, 4.42, 6.94, "State preparation (once)", top=True, color=BLUE, size=16)
    for x0, x1, cx in ((5.31, 9.78, 10.45), (11.36, 15.83, 16.5)):
        bracket(ax, x0, x1, 6.94, "Trainable local rotations", top=True, size=16)
        text(ax, cx, 7.26, "CNOT", 15, NAVY)
    ax.plot([4.88, 4.88], [3.75, 7.44], color="#bec6d0", ls=(0, (4, 4)), lw=1.2)
    ax.plot([11.03, 11.03], [3.75, 7.44], color="#bec6d0", ls=(0, (4, 4)), lw=1.2)

    for q, y in enumerate((Y0, Y1)):
        ax.plot([1.36, 17.36], [y, y], color=INK, lw=1.7, zorder=2)
        text(ax, 0.75, y, rf"$|0\rangle\ q_{q}$", 24)
    gate(ax, 2.62, Y0, r"$R_y(2\alpha)$", encoding=True)
    cnot(ax, 4.14, encoding=True)
    for layer, (a, b, c, cx) in enumerate(LAYER_X, start=1):
        for q, y in enumerate((Y0, Y1)):
            for index, (x, axis) in enumerate(((a, "z"), (b, "y"), (c, "z")), start=1):
                gate(ax, x, y, rf"$R_{axis}(\theta_{{{layer},{q},{index}}})$")
        cnot(ax, cx)

    bracket(ax, 1.86, 4.42, 3.56, "Geometry-defined input state", color=BLUE, size=15)
    text(ax, 3.14, 2.72, r"$\sqrt{\mu_1}|00\rangle+\sqrt{\mu_2}|11\rangle$", 23, BLUE)
    for layer, (x0, x1) in enumerate(((5.31, 10.69), (11.36, 16.74)), start=1):
        bracket(ax, x0, x1, 3.56, rf"$U_{layer}(\theta_{layer})$", size=20)
    bracket(ax, 5.31, 16.74, 2.63,
            "Variational block repeats for " + r"$\ell=1,\ldots,L$" + "; no data re-uploading",
            dashed=True, size=16)

    box(ax, 17.36, 3.76, 2.05, 2.70, "#f5faf6", GREEN, radius=0.14)
    text(ax, 18.385, 6.00, "Observable\nreadout", 18, GREEN, "bold")
    text(ax, 18.385, 5.22, r"$r_j=\langle O_j\rangle$", 23, GREEN)
    text(ax, 18.385, 4.67, r"$j=1,\ldots,12$", 20, GREEN)
    text(ax, 18.385, 4.10, "Multiple settings", 13, GRAY)
    arrow(ax, 19.41, 20.08, 5.11)
    box(ax, 20.08, 4.40, 1.90, 1.43, GREEN_FILL, GREEN, radius=0.12)
    text(ax, 21.03, 5.11, "Affine head\n+ sigmoid", 19, GREEN)
    text(ax, 21.03, 3.96, "12 weights + 1 bias", 14, GREEN)
    arrow(ax, 21.98, 22.60, 5.11)
    text(ax, 23.5, 5.29, r"$p_{\mathrm{corner}}$", 26, GREEN)
    text(ax, 23.5, 4.79, "Corner / junction\nprobability", 15, GREEN)
    text(ax, 21.00, 2.84, r"$p_{\mathrm{corner}}=\sigma(w^{\mathsf{T}}r+b)$", 23, GREEN)
    text(ax, 21.00, 2.30, "12 circuit angles + 13 head parameters", 15, GRAY)

    # Explicit definitions keep the gate angle and richer readout unambiguous.
    box(ax, 0.55, 0.28, 10.42, 1.47, "#f6f9fe", "#d8e4f3", radius=0.12)
    text(ax, 0.85, 1.46, "ENCODING", 12, BLUE, "bold", ha="left")
    text(ax, 0.85, 0.98,
         r"$\mu_i=\lambda_i/(\lambda_1+\lambda_2),\quad \lambda_1+\lambda_2>0$",
         20, INK, ha="left")
    text(ax, 0.85, 0.50,
         r"$\alpha=\arccos\sqrt{\mu_1}=\arcsin\sqrt{\mu_2}$" + "  (input-dependent, not trainable)",
         17, INK, ha="left")
    box(ax, 11.23, 0.28, 13.02, 1.47, "#f5faf6", "#d7e7dc", radius=0.12)
    text(ax, 11.53, 1.46, "READOUT OPERATORS", 12, GREEN, "bold", ha="left")
    text(ax, 11.53, 0.98,
         r"$XI,\ YI,\ ZI,\ IX,\ IY,\ IZ,\ XX,\ YY,\ ZZ,\ "
         r"\frac{XY+YX}{2},\ \frac{XZ+ZX}{2},\ \frac{YZ+ZY}{2}$",
         19, INK, ha="left")
    text(ax, 11.53, 0.50,
         r"$AB=A\otimes B$" + "; different measurement settings use separate circuit copies.",
         15, GRAY, ha="left")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for item in ax.texts:
        bounds = item.get_window_extent(renderer)
        if bounds.x0 < 0 or bounds.y0 < 0 or bounds.x1 > fig.bbox.width or bounds.y1 > fig.bbox.height:
            raise RuntimeError(f"Text escapes the figure: {item.get_text()}")
    description = (
        "Current SchmidtQPPQNN2 implementation, not archived Table 6 checkpoint reconstruction. "
        "Ry(2 alpha) on q0 then CNOT(0,1) prepares the Schmidt state once. "
        "Two Rz-Ry-Rz/CNOT layers, 12 observables, 25 trainable parameters. "
        "State-preparation angle is not trainable. Zero-energy inputs use the implementation's "
        "[mu1,mu2]=[1,0] fallback. Rotations use one-based parameter labels in the drawing."
    )
    fig.savefig(targets[0], dpi=dpi, facecolor="white", metadata={"Description": description})
    fig.savefig(targets[1], facecolor="white",
                metadata={"Title": "Schmidt-QPP circuit", "Description": description, "Date": None})
    plt.close(fig)
    for target in targets:
        print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs")
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--verify", action="store_true", help="Check the drawn circuit against the local PyTorch model.")
    parser.add_argument("--replace", action="store_true", help="Regenerate only the two named diagram outputs.")
    args = parser.parse_args()
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    if args.verify:
        verify_circuit()
    draw(args.output_dir, args.dpi, args.replace)


if __name__ == "__main__":
    main()
