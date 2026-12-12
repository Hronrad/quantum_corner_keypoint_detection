"""Train and evaluate nested multiscale PSQR on the frozen corner patches."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import scipy
from scipy import ndimage
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from multiscale_psqr import DIMS, SCALES, MLPBank, QuantumBank, tensors, describe, q_input, mlp_input
from run_qpp_schmidt_gaussian_noise_aware import load_dataset, noisy_image as gaussian
from run_qpp_schmidt_saltpepper_noise_aware import noisy_image as impulse
from run_phase_schmidt_matched_comparison import (
    average_precision_score, select_threshold, metrics, sha256, write_csv, write_json,
)


def patches_for(images, split, condition="clean", seed=0):
    ids, xy = split["ids"], np.rint(split["centers"]).astype(int)
    result = np.empty((len(ids), 9, 9), np.float32)
    zoom = {"zoom_0.8": .8, "zoom_1.25": 1.25}.get(condition, 1.)
    dy, dx = np.mgrid[-4:5, -4:5] / zoom
    for i in np.unique(ids):
        image = images[i]
        if condition.startswith("gaussian_"):
            image = gaussian(image, float(condition.split("_")[1]), "test", seed, int(i))
        elif condition == "sp_0.03":
            image = impulse(image, .03, "test", seed, int(i))
        elif condition == "blur_0.9":
            image = ndimage.gaussian_filter(image, .9, mode="reflect")
        elif condition not in ("clean", "zoom_0.8", "zoom_1.25"):
            raise ValueError(condition)
        loc = np.flatnonzero(ids == i)
        # mirror matches np.pad(..., mode="reflect") in qcd_data.synthetic.
        coords = [xy[loc, 1, None, None] + dy, xy[loc, 0, None, None] + dx]
        result[loc] = ndimage.map_coordinates(image, coords, order=1, mode="mirror")
    return result


def test_views(noise_seeds):
    return [(s, 0) for s in ("clean", "blur_0.9", "zoom_0.8", "zoom_1.25")] + [
        (s, seed) for s in ("gaussian_0.04", "gaussian_0.08", "sp_0.03") for seed in noise_seeds]


def groups(d):
    q = ["spectral", "full", "side_only"]
    if d > 2:
        q += ["single_spectral", "single_full"]
    return [q, ["mlp_spectral"], ["mlp_full"]]


def pack(names, desc, one):
    if names[0].startswith("mlp"):
        return np.stack([mlp_input(name, desc) for name in names])
    return np.stack([q_input(name, desc, one) for name in names])


def make_model(names, d, seeds, n_inputs):
    if names[0].startswith("mlp"):
        return MLPBank(n_inputs, seeds)
    return QuantumBank(d, seeds * len(names))


@torch.no_grad()
def scores(model, values, nseeds, batch):
    scores = []
    for x in values.split(batch, dim=1):
        y = model(x.repeat_interleave(nseeds, dim=0))
        scores.append(y)
    return torch.sigmoid(torch.cat(scores, dim=1).double()).cpu().numpy()


def fit(args, names, d, train, val, labels, val_y, directory):
    start = time.perf_counter()
    seeds, ns = args.seeds, len(args.seeds)
    keys = [(name, seed) for name in names for seed in seeds]
    model = make_model(names, d, seeds, train.shape[-1]).to(args.device)
    count = sum(p.numel() for p in model.parameters()) // len(keys)
    x = torch.as_tensor(train, device=args.device)
    vx = torch.as_tensor(val, device=args.device)
    y = torch.as_tensor(labels, dtype=torch.float32, device=args.device)
    weight = torch.tensor(float((len(labels)-labels.sum())/labels.sum()), device=args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    streams = [np.random.default_rng(seed + 100000) for seed in seeds]
    rows = torch.arange(len(names), device=args.device).repeat_interleave(ns)[:, None]
    best_ap = np.full(len(keys), -np.inf)
    selected = np.zeros(len(keys), int)
    params = dict(model.named_parameters())
    checkpoints = {k: torch.empty_like(v) for k, v in params.items()}
    history = []
    for epoch in range(1, args.epochs + 1):
        order = np.stack([g.permutation(len(labels)) for g in streams])
        indices = torch.as_tensor(order, device=args.device).repeat(len(names), 1)
        for batch in indices.split(args.batch, dim=1):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[rows, batch])
            loss = F.binary_cross_entropy_with_logits(logits, y[batch], pos_weight=weight, reduction="none")
            loss.mean(1).sum().backward()
            optimizer.step()
        if epoch % args.interval and epoch != args.epochs:
            continue
        pred = scores(model, vx, ns, args.batch)
        if not np.isfinite(pred).all():
            raise RuntimeError("Non-finite validation scores")
        ap = np.array([average_precision_score(val_y, p) for p in pred])
        history.append(ap)
        improved = ap > best_ap
        selected[improved] = epoch
        best_ap = np.maximum(best_ap, ap)
        with torch.no_grad():
            mask = torch.as_tensor(improved, device=args.device)
            for k, p in params.items():
                checkpoints[k].copy_(torch.where(mask.view(-1, *([1]*(p.ndim-1))), p, checkpoints[k]))
        if epoch % 20 == 0:
            print(f"  epoch {epoch}: {time.perf_counter()-start:.1f}s", flush=True)
    model.load_state_dict(checkpoints, strict=False)
    pred = scores(model, vx, ns, args.batch)
    summary = []
    for j, (name, seed) in enumerate(keys):
        threshold, f1 = select_threshold(val_y, pred[j])
        summary.append(dict(model=name, seed=seed, parameters=count, epoch=int(selected[j]),
                            val_ap=float(best_ap[j]), threshold=threshold, val_f1=f1))
    directory.mkdir(parents=True)
    np.savez_compressed(directory/"selected.npz", validation=pred, val_ap_history=np.stack(history),
                        **{k: v.cpu().numpy() for k, v in checkpoints.items()})
    write_csv(directory/"models.csv", summary)
    print(f"  {names}: {len(keys)} fits, {time.perf_counter()-start:.1f}s", flush=True)
    return summary


def run(args):
    out = args.output
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose a new output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    data, images, audit, _ = load_dataset(args.data, args.smoke)
    views = test_views(args.noise_seeds)
    ids = data["train"]["ids"]
    chosen = np.random.default_rng(731).permutation(np.unique(ids))
    subsets = {"all": np.arange(len(ids)),
               "few": np.flatnonzero(np.isin(ids, chosen[:max(1, len(chosen)//5)]))}
    protocol = dict(status="training", smoke=args.smoke, seeds=args.seeds, views=views,
                    scales=SCALES, dims=DIMS, epochs=args.epochs, batch=args.batch, lr=args.lr,
                    eval_interval=args.interval, splits=audit, few_image_ids=np.unique(ids[subsets["few"]]).tolist(),
                    data_sha256=sha256(args.data), device=args.device, python=platform.python_version(),
                    scipy=scipy.__version__, torch=torch.__version__, numpy=np.__version__,
                    sources={p: sha256(ROOT/"scripts"/p) for p in (
                        "multiscale_psqr.py", "run_multiscale_psqr.py", "run_phase_schmidt_matched_comparison.py",
                        "run_qpp_schmidt_gaussian_noise_aware.py", "run_qpp_schmidt_saltpepper_noise_aware.py")})
    write_json(out/"protocol.json", protocol)
    gram = {}
    for split in ("train", "val"):
        gram[split] = tensors(patches_for(images, data[split]))
        check_spectrum(gram[split], data[split])
    print("Train/validation: 2D spectra verified against archive", flush=True)
    train_y, val_y = data["train"]["labels"], data["val"]["labels"]
    registry = []
    for d in DIMS:
        for names in groups(d):
            info = {s: pack(names, describe(g, d), describe(g, 2)) for s, g in gram.items()}
            for budget, idx in subsets.items():
                path = out/f"d{d}"/budget/names[0]
                print(f"{d}D {budget} {names[0]}", flush=True)
                records = fit(args, names, d, info["train"][:, idx], info["val"],
                              train_y[idx], val_y, path)
                registry.append((d, budget, names, path, records))
    protocol.update(status="testing", training_seconds=time.perf_counter()-started)
    write_json(out/"protocol.json", protocol)
    test = data["test"]
    grams = [tensors(patches_for(images, test, cond, seed)) for cond, seed in views]
    check_spectrum(grams[0], test)
    np.savez_compressed(out/"split.npz", **{f"{s}_{k}": data[s][k] for s in data for k in ("labels", "ids", "centers")})
    raw = []
    for d in DIMS:
        descriptions = [(describe(g, d), describe(g, 2)) for g in grams]
        for dim, budget, names, path, records in registry:
            if dim != d:
                continue
            size = pack(names, *descriptions[0]).shape[-1]
            model = make_model(names, d, args.seeds, size).to(args.device)
            with np.load(path/"selected.npz") as params, torch.no_grad():
                for k, p in model.named_parameters():
                    p.copy_(torch.from_numpy(params[k]))
            predictions = []
            for (cond, rep), desc in zip(views, descriptions):
                x = torch.as_tensor(pack(names, *desc), device=args.device)
                probs = scores(model, x, len(args.seeds), args.batch)
                if not np.isfinite(probs).all():
                    raise RuntimeError("Non-finite test prediction")
                predictions.append(probs)
                for rec, prob in zip(records, probs):
                    raw.append(dict(d=d, budget=budget, condition=cond, repeat=rep, **rec,
                                    **metrics(test["labels"], prob, rec["threshold"])))
            np.savez_compressed(path/"predictions.npz", scores=np.stack(predictions))
        print(f"{d}D test complete", flush=True)
    write_csv(out/"raw.csv", raw)
    protocol.update(status="complete", elapsed_seconds=time.perf_counter()-started,
                    fits=sum(len(r[-1]) for r in registry), test_rows=len(raw))
    write_json(out/"protocol.json", protocol)
    print(f"Done: {protocol['fits']} fits in {protocol['elapsed_seconds']:.1f}s", flush=True)


def check_spectrum(gram, split):
    eigenvalues = np.linalg.eigvalsh(gram[:, :2, :2])[:, ::-1]
    np.testing.assert_allclose(eigenvalues, split["spectrum"], atol=2e-6, rtol=1e-6)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT/"data/feature_dataset_extended.npz")
    p.add_argument("--output", type=Path, default=ROOT/"outputs/multiscale_psqr")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--interval", type=int, default=5)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=.01)
    p.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 41, 53, 67])
    p.add_argument("--noise-seeds", type=int, nargs="+", default=[1001, 2003, 3001])
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    if min(a.epochs, a.interval, a.batch, a.lr) <= 0 or any(
            min(v) < 0 or len(set(v)) != len(v) for v in (a.seeds, a.noise_seeds)):
        p.error("Use positive training settings and unique nonnegative seeds.")
    if a.smoke:
        a.output = a.output.with_name(a.output.name+"_smoke")
        a.seeds, a.noise_seeds, a.epochs, a.interval = a.seeds[:1], a.noise_seeds[:1], 2, 1
    return a


if __name__ == "__main__":
    run(parse_args())
