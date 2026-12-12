"""Fixed-step, nested sample-efficiency experiment: 16D Full PSQR vs matrix MLP."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import train_multiscale_few as previous
import torch
from torch.nn import functional as F
import run_multiscale_few_corruptions as other
from run_multiscale_psqr_gaussian import SIGMAS

base = previous.base
ROOT = base.ROOT
OUT = ROOT/"outputs/psqr_sample_efficiency"
RATIOS = (5, 10, 20, 40, 60, 80, 100)
STEPS = (240, 1200)
BATCH = 225
MODELS = ("full", "mlp_full")
LEVELS = {"gaussian": SIGMAS, **other.LEVELS}


def nested_subsets(ids):
    """Five rotations of the original 731 permutation, one distinct full training set."""
    order = np.random.default_rng(731).permutation(np.unique(ids))
    if len(order) != 180:
        raise ValueError("Expected 180 training images")
    return {p: [np.sort(np.roll(order, -36*j)[:p*len(order)//100])
                for j in range(1 if p == 100 else 5)] for p in RATIOS}


def batches(indices, seed, steps, size=BATCH):
    """All samples once per shuffle, no partial updates."""
    if len(indices) % size or steps*size % len(indices):
        raise ValueError("Require an integer number of complete passes and full-sized batches")
    rng = np.random.default_rng(seed+100000)
    n = steps*size//len(indices)
    return np.stack([rng.permutation(indices) for _ in range(n)]).reshape(steps, size)


def features(patches):
    desc = base.describe(base.tensors(patches), 16)
    return {"full": base.q_input("full", desc, desc), "mlp_full": base.mlp_input("mlp_full", desc)}


def save_snapshot(net, vx, val_y, folder, step, runs, batch):
    pred = base.scores(net, vx.unsqueeze(0), len(runs), batch)
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite validation scores")
    info = []
    for row, scores in zip(runs, pred):
        cutoff, val_f1 = base.select_threshold(val_y, scores)
        info.append(dict(**row, threshold=cutoff, validation_f1=val_f1,
                         validation_ap=base.average_precision_score(val_y, scores), steps=step))
    path = folder / f"step_{step}"
    path.mkdir(parents=True)
    base.write_csv(path/"models.csv", info)
    np.savez_compressed(path/"model.npz", validation=pred,
                        **{k: v.detach().cpu().numpy() for k, v in net.named_parameters()})


def train_ratio(args, p, subsets, train, val, tx, vx, seeds, lr, steps):
    idx = [np.flatnonzero(np.isin(train["ids"], group)) for group in subsets]
    n = 4500*p//100
    for items in idx:
        if len(items) != n or train["labels"][items].sum()*5 != n:
            raise ValueError("Training subset size or class balance mismatch")
    # Exactly the same index tensor drives both model families.
    order = np.stack([batches(items, s, steps[-1]) for items in idx for s in seeds], axis=1)
    digest = hashlib.sha256(order.tobytes()).hexdigest()
    order = torch.as_tensor(order, device=args.device)
    y = torch.as_tensor(train["labels"], dtype=torch.float32, device=args.device)
    weight = torch.tensor(4., device=args.device)
    start = time.perf_counter()
    for name in MODELS:
        x = torch.as_tensor(tx[name], device=args.device)
        v = torch.as_tensor(vx[name], device=args.device)
        net = base.make_model([name], 16, seeds*len(idx), x.shape[1]).to(args.device)
        params = sum(w.numel() for w in net.parameters())//order.shape[1]
        assert params == (97 if name == "full" else 561)
        runs = [dict(model=name, percent=p, cohort=g+1, seed=s, images=n//25, patches=n,
                     parameters=params, batch_sha256=digest) for g in range(len(idx)) for s in seeds]
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)
        for step, batch in enumerate(order.unbind(), 1):
            optimizer.zero_grad(set_to_none=True)
            logits = net(x[batch])
            loss = F.binary_cross_entropy_with_logits(logits, y[batch], pos_weight=weight, reduction="none")
            loss.mean(1).sum().backward()
            optimizer.step()
            if step in steps:
                assert all(int(st["step"]) == step for st in optimizer.state.values())
                save_snapshot(net, v, val["labels"], args.output/f"p{p}"/name, step, runs, 128)
                print(f"{p}% {name}, step {step}, runs={len(runs)}, elapsed {time.perf_counter()-start:.1f}s", flush=True)
    return digest


def train(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Choose a new output directory")
    ref, data, images, blocks = previous.load_data(args)
    subsets = nested_subsets(data["train"]["ids"])
    np.testing.assert_array_equal(subsets[20], blocks)
    steps = (240,) if args.smoke else STEPS
    seeds = ref["seeds"][:1] if args.smoke else ref["seeds"]
    repeats = [s for c, s in ref["views"] if c == "gaussian_0.08"]
    meta = dict(status="training", smoke=args.smoke, steps=steps, primary=steps[-1],
                ratios=RATIOS, batch_size=BATCH, optimizer="Adam", lr=ref["lr"], pos_weight=4,
                thresholds="per-step maximum F1 on clean validation only, ties lowest cutoff; no early stopping",
                cohorts={p:[sub.tolist() for sub in sets] for p, sets in subsets.items()},
                seeds=seeds, levels=LEVELS, repeats=repeats, device=args.device, torch=torch.__version__,
                numpy=np.__version__, data_hash=base.sha256(args.data), source_hash=base.sha256(__file__),
                views_module_hash=base.sha256(other.__file__), schedules={})
    args.output.mkdir(parents=True, exist_ok=True)
    base.write_json(args.output/"protocol.json", meta)
    tx, vx = [features(base.patches_for(images, data[k])) for k in ("train", "val")]
    for p, sets in subsets.items():
        meta["schedules"][p] = train_ratio(args, p, sets, data["train"], data["val"], tx, vx, seeds, ref["lr"], steps)
    meta["status"] = "trained"
    base.write_json(args.output/"protocol.json", meta)


def options(description, smoke_allowed=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, default=ROOT/"data/feature_dataset_extended.npz")
    parser.add_argument("--archive", type=Path, default=ROOT/"outputs/multiscale_psqr")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    if smoke_allowed:
        parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if getattr(args, "smoke", False):
        args.output = args.output.with_name(args.output.name+"_smoke")
    torch.set_num_threads(2 if args.device == "cuda" else 6)
    torch.use_deterministic_algorithms(True)
    return args


if __name__ == "__main__":
    train(options(__doc__, True))
