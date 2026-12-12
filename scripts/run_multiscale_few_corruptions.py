"""Frozen 20%-training PSQR: impulse, shot and multiplicative noise, plus blur."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
from scipy import ndimage
import eval_multiscale_few as few
import torch

base = few.base
ROOT = base.ROOT
DEFAULT_OUT = ROOT/"outputs/multiscale_psqr_few_corruptions"
LEVELS = {
    "impulse": (0., .005, .01, .02, .03, .04, .05, .06, .08, .10, .12, .15, .20),
    "shot": tuple(i/40 for i in range(13)),
    "speckle": tuple(i/20 for i in range(13)),
    "blur": tuple(3*i/20 for i in range(13)),
}
ANCHORS = {("clean", 0.): "clean", ("impulse", .03): "sp_0.03", ("blur", .9): "blur_0.9"}


def schedule(seeds):
    return [("clean", 0., 0)] + [
        (kind, level, rep) for kind, levels in LEVELS.items()
        for level in levels[1:] for rep in ([0] if kind == "blur" else seeds)]


def corrupt(image, kind, level, seed, image_id):
    """Distort an entire [0,1] image before extracting any candidate patch."""
    if level == 0:
        return image.copy()
    if kind == "impulse":
        return base.impulse(image, level, "test", seed, image_id)
    if kind == "blur":
        return ndimage.gaussian_filter(image, level, mode="reflect")
    if kind == "shot":
        # alpha = 1/sqrt(peak count). Separate RNG stream at each photon budget.
        rng = np.random.default_rng([4501, seed, image_id, int(round(level*1000))])
        out = rng.poisson(image.astype(np.float64)/(level**2)) * (level**2)
    elif kind == "speckle":
        rng = np.random.default_rng([4502, seed, image_id])
        out = image*(1 + level*rng.standard_normal(image.shape))
    else:
        raise ValueError(kind)
    return np.clip(out, 0., 1.).astype(np.float32)


def setup(args):
    inputs = SimpleNamespace(archive=args.archive, data=args.data, output=args.few, device=args.device)
    ref, data, images, subsets = few.training.load_data(inputs)
    prev = json.loads((args.few/"protocol.json").read_text(encoding="utf-8"))
    if prev["status"] != "complete" or prev["reference_sha256"] != base.sha256(args.archive/"protocol.json"):
        raise ValueError("Expected completed five-subset reference")
    for i, subset in enumerate(subsets, 1):
        np.testing.assert_array_equal(subset, prev["cohort_images"][str(i)])
    models = [(d, names, *few.assemble(inputs, d, names, ref, data["val"]["labels"]))
              for d in base.DIMS for names in base.groups(d)]
    records = [r for _, _, _, runs in models for r in runs]
    if [{k: str(v) for k, v in row.items()} for row in records] != few.read_csv(args.few/"checkpoints.csv"):
        raise ValueError("Reference checkpoint order or thresholds changed")
    old_views = {tuple(view): i for i, view in enumerate(prev["views"])}
    seeds = [seed for name, seed in old_views if name == "sp_0.03"]
    if len(seeds) != 3:
        raise ValueError("Expected three reference noise seeds")
    with np.load(args.few/"by_image.npz") as old:
        np.testing.assert_array_equal(old["ids"], np.unique(data["test"]["ids"]))
        anchors = {key: old["counts"][i] for key, i in old_views.items() if key[0] in ANCHORS.values()}
    return data["test"], images, models, records, anchors, seeds


def predict(images, test, ids, models, view):
    changed = images.copy()
    for i in ids:
        changed[i] = corrupt(images[i], *view, int(i))
    gram = base.tensors(base.patches_for(changed, test))
    info = {d: base.describe(gram, d) for d in base.DIMS}
    results = []
    for d, names, model, runs in models:
        device = next(model.parameters()).device
        x = torch.as_tensor(base.pack(names, info[d], info[2]), device=device)
        # Chunk inference to keep the largest 125-model bank within modest VRAM.
        batch = min(256, 8192//d**2) if not names[0].startswith("mlp") else 256
        results.append(base.scores(model, x, len(runs)//len(names), batch))
    return np.concatenate(results)


def run(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Please choose an empty --output directory")
    torch.set_num_threads(6 if args.device == "cpu" else 2)
    torch.use_deterministic_algorithms(True)
    test, images, models, records, anchors, seeds = setup(args)
    ids, inverse = np.unique(test["ids"], return_inverse=True)
    index = np.stack([np.flatnonzero(inverse == i) for i in range(len(ids))])
    labels = test["labels"][index]
    cutoffs = np.array([rec["threshold"] for rec in records])[:, None, None]
    views = schedule(seeds)
    if args.check:
        views = [v for v in views if v[:2] in ANCHORS]
    counts, ap, checked = [], [], {}
    start = time.perf_counter()
    for j, view in enumerate(views, 1):
        p = predict(images, test, ids, models, view)
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite prediction")
        pos = p[:, index] >= cutoffs
        count = np.stack(((pos*labels).sum(-1), pos.sum(-1)), axis=-1).astype(np.uint8)
        counts.append(count)
        ap.append([base.average_precision_score(test["labels"], prob) for prob in p])
        if view[:2] in ANCHORS:
            old = anchors[ANCHORS[view[:2]], view[2]]
            error = int(np.abs(count.astype(int)-old).sum())
            checked[f"{view[0]}_{view[2]}"] = error
            if error:
                raise ValueError(f"Anchor mismatch: {view} ({error} counts)")
        if j % 10 == 0 or j == len(views) or j <= 3 or args.check:
            print(f"{j}/{len(views)}: {view} elapsed={time.perf_counter()-start:.1f}s", flush=True)
    if len(checked) != len(anchors):
        raise ValueError("Not all reference conditions checked")
    if args.check:
        return
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    base.write_csv(out/"checkpoints.csv", records)
    np.savez_compressed(out/"scores.npz", counts=np.stack(counts), ap=np.asarray(ap),
                        ids=ids, positives=labels.sum(1))
    base.write_json(out/"protocol.json", dict(
        views=views, levels=LEVELS, noise_seeds=seeds, device=args.device,
        n_records=len(views)*len(records), anchor_errors=checked, script_hash=base.sha256(__file__),
        previous_hash=base.sha256(args.few/"protocol.json"), data_hash=base.sha256(args.data),
        counts="view x checkpoint x test image x [true positive, predicted positive]",
        ap="view x checkpoint; non-interpolated average precision"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"data/feature_dataset_extended.npz")
    parser.add_argument("--archive", type=Path, default=ROOT/"outputs/multiscale_psqr")
    parser.add_argument("--few", type=Path, default=ROOT/"outputs/multiscale_psqr_few")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--check", action="store_true", help="Only replay the five archived views; write nothing.")
    run(parser.parse_args())
