"""Score the five frozen cohorts under paired Gaussian, impulse, blur and zoom tests."""
from collections import defaultdict
import json
import numpy as np
import train_multiscale_few as training
import torch
from run_multiscale_psqr_gaussian import read_csv, SIGMAS

base = training.base


def assemble(args, d, names, ref, val_y):
    """Concatenate model-major, cohort-major, seed-major parameters for batched evaluation."""
    seeds = ref["seeds"]
    inputs = (d + 2 if names[0] == "mlp_spectral" else d*(d+1)//2 + 2)
    model = base.make_model(names, d, seeds*5, inputs)
    values = defaultdict(list)
    records = []
    for group in range(1, 6):
        source = (args.archive/f"d{d}"/"few" if group == 1
                  else args.output/f"group{group}"/f"d{d}") / names[0]
        rows = read_csv(source/"models.csv")
        if [(r["model"], int(r["seed"])) for r in rows] != [(n, s) for n in names for s in seeds]:
            raise ValueError("Model and seed order mismatch")
        with np.load(source/"selected.npz") as params:
            for j, row in enumerate(rows):
                threshold, _ = base.select_threshold(val_y, params["validation"][j])
                if threshold != float(row["threshold"]):
                    raise ValueError("Archived threshold differs from validation")
                records.append(dict(d=d, model=row["model"], cohort=group, seed=int(row["seed"]),
                                    threshold=threshold))
            for k, _ in model.named_parameters():
                values[k].append(params[k])
    order = np.arange(len(records)).reshape(5, len(names), len(seeds)).transpose(1, 0, 2).ravel()
    with torch.no_grad():
        for k, p in model.named_parameters():
            p.copy_(torch.from_numpy(np.concatenate(values[k])[order]))
    return model.eval().to(args.device), [records[i] for i in order]


def views(ref):
    repeats = [seed for name, seed in ref["views"] if name == "gaussian_0.08"]
    if len(repeats) != 3:
        raise ValueError("Three reference noise seeds required")
    noise = [(f"gaussian_{s:.2f}", r) for s in SIGMAS[1:] for r in repeats]
    other = [(c, r) for c, r in ref["views"] if not c.startswith("gaussian_") and c != "clean"]
    return [("clean", 0)] + noise + other


def evaluate(args):
    ref, data, images, splits = training.load_data(args)
    out = args.output
    meta = json.loads((out/"protocol.json").read_text(encoding="utf-8"))
    if meta["status"] != "trained" or meta["reference_sha256"] != base.sha256(args.archive/"protocol.json"):
        raise ValueError("Need fresh completed training on this archive")
    for i, ids in enumerate(splits, 1):
        np.testing.assert_array_equal(ids, meta["cohort_images"][str(i)])
    models = [(d, names, *assemble(args, d, names, ref, data["val"]["labels"]))
              for d in base.DIMS for names in base.groups(d)]
    records = [r for d, names, net, runs in models for r in runs]
    thresholds = np.array([r["threshold"] for r in records])
    original = {(int(r["d"]), r["model"], int(r["seed"]), r["condition"], int(r["repeat"])): r
                for r in read_csv(args.archive/"raw.csv") if r["budget"] == "few"}
    test = data["test"]
    image_ids, inverse = np.unique(test["ids"], return_inverse=True)
    index = np.stack([np.flatnonzero(inverse == i) for i in range(len(image_ids))])
    labels = test["labels"][index]
    counts = []
    raw, checks = [], 0
    for j, (cond, rep) in enumerate(views(ref)):
        g = base.tensors(base.patches_for(images, test, cond, rep))
        desc = {d: base.describe(g, d) for d in base.DIMS}
        banks = []
        for d, names, model, runs in models:
            x = torch.as_tensor(base.pack(names, desc[d], desc[2]), device=args.device)
            banks.append(base.scores(model, x, len(runs)//len(names), ref["batch"]))
        probs = np.concatenate(banks)
        if not np.isfinite(probs).all():
            raise ValueError("Non-finite prediction")
        pos = (probs >= thresholds[:, None])[:, index]
        counts.append(np.stack([(pos*labels).sum(-1), pos.sum(-1)], axis=-1).astype(np.uint8))
        for rec, p in zip(records, probs):
            metrics = base.metrics(test["labels"], p, rec["threshold"])
            key = rec["d"], rec["model"], rec["seed"], cond, rep
            if rec["cohort"] == 1 and key in original:
                for k in ("tp", "fp", "tn", "fn"):
                    if int(original[key][k]) != metrics[k]:
                        raise ValueError(f"Failed to reproduce group 1: {key} {k}")
                checks += 1
            raw.append(dict(condition=cond, repeat=rep, **rec, **metrics))
        if j % 10 == 0:
            print(f"{j+1}/{len(views(ref))} views: {cond}", flush=True)
    if checks != len(original):
        raise ValueError("Incomplete comparison to previous few-shot experiments")
    base.write_csv(out/"raw.csv", raw)
    base.write_csv(out/"checkpoints.csv", records)
    np.savez_compressed(out/"by_image.npz", counts=np.stack(counts), positives=labels.sum(1), ids=image_ids)
    meta.update(status="complete", views=views(ref), records=len(raw), archive_checks=checks,
                evaluation_sha256=base.sha256(__file__), runs=len(records), eval_device=args.device,
                counts_layout="views x checkpoints.csv x test image x [TP, predicted positive]")
    base.write_json(out/"protocol.json", meta)
    print(f"Audited {checks} reference entries, evaluated {len(raw)} rows.")


if __name__ == "__main__":
    evaluate(training.arguments(__doc__))
