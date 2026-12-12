"""Five disjoint 20%-training cohorts for the frozen multiscale PSQR benchmark."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import run_multiscale_psqr as base
import torch


def cohorts(ids):
    """Keep the original first fifth, use the remaining four fifths as replications."""
    shuffled = np.random.default_rng(731).permutation(np.unique(ids))
    return [np.sort(block) for block in np.split(shuffled, 5)]


def load_data(args):
    ref = json.loads((args.archive/"protocol.json").read_text(encoding="utf-8"))
    if ref["status"] != "complete" or ref["smoke"] or base.sha256(args.data) != ref["data_sha256"]:
        raise ValueError("Expected frozen full-size reference dataset")
    for name, digest in ref["sources"].items():
        if base.sha256(base.ROOT/"scripts"/name) != digest:
            raise ValueError(f"Reference code changed: {name}")
    data, images, audit, _ = base.load_dataset(args.data, False)
    if audit != ref["splits"]:
        raise ValueError("Dataset split changed")
    splits = cohorts(data["train"]["ids"])
    np.testing.assert_array_equal(splits[0], ref["few_image_ids"])
    return ref, data, images, splits


def train(args):
    out = args.output
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use an empty output directory")
    ref, data, images, splits = load_data(args)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(status="training", reference_sha256=base.sha256(args.archive/"protocol.json"),
                fit_script_sha256=base.sha256(__file__), device=args.device,
                cohort_images={i: g.tolist() for i, g in enumerate(splits, 1)}, reused_cohort=1,
                **{k: ref[k] for k in ("seeds", "epochs", "batch", "lr", "eval_interval",
                                       "scales", "dims", "data_sha256")})
    base.write_json(out/"protocol.json", meta)
    settings = SimpleNamespace(device=args.device, seeds=ref["seeds"], lr=ref["lr"],
                               batch=ref["batch"], epochs=ref["epochs"], interval=ref["eval_interval"])
    # Use only train/validation images until all checkpoints have been selected.
    train, val = data["train"], data["val"]
    grams = [base.tensors(base.patches_for(images, s)) for s in (train, val)]
    nfits = 0
    for d in base.DIMS:
        inputs = [(base.describe(g, d), base.describe(g, 2)) for g in grams]
        for names in base.groups(d):
            x, vx = [base.pack(names, desc, one) for desc, one in inputs]
            for cohort, ids in enumerate(splits[1:], 2):
                idx = np.flatnonzero(np.isin(train["ids"], ids))
                if len(idx) != 900 or train["labels"][idx].sum() != 180:
                    raise ValueError("Training cohort not balanced like the original")
                path = out/f"group{cohort}"/f"d{d}"/names[0]
                print(f"Group {cohort}, {d}D, {names[0]}", flush=True)
                result = base.fit(settings, names, d, x[:, idx], vx, train["labels"][idx], val["labels"], path)
                nfits += len(result)
    meta.update(status="trained", new_fits=nfits)
    base.write_json(out/"protocol.json", meta)


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--archive", type=Path, default=base.ROOT/"outputs/multiscale_psqr")
    parser.add_argument("--data", type=Path, default=base.ROOT/"data/feature_dataset_extended.npz")
    parser.add_argument("--output", type=Path, default=base.ROOT/"outputs/multiscale_psqr_few")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    return parser.parse_args()


if __name__ == "__main__":
    train(arguments(__doc__))
