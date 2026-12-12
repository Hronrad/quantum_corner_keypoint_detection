"""Evaluate all locked PSQR/MLP checkpoints against identical corrupted images."""
import json
import time
import numpy as np
import train_psqr_sample_efficiency as exp
import torch
from run_multiscale_psqr_gaussian import read_csv

base = exp.base


def test_schedule(repeats):
    return exp.other.schedule(repeats) + [
        ("gaussian", sigma, r) for sigma in exp.SIGMAS[1:] for r in repeats]


def restore(args, meta, name, val_y):
    stored = []
    runs = []
    for step in meta["steps"]:
        for p in exp.RATIOS:
            folder = args.output/f"p{p}"/name/f"step_{step}"
            records = read_csv(folder/"models.csv")
            ids = [(g, s) for g in range(1, len(meta["cohorts"][str(p)])+1) for s in meta["seeds"]]
            if [(int(r["cohort"]), int(r["seed"])) for r in records] != ids:
                raise ValueError("Unexpected run order")
            with np.load(folder/"model.npz") as params:
                for i, r in enumerate(records):
                    threshold, val_f1 = base.select_threshold(val_y, params["validation"][i])
                    if (float(r["threshold"]), float(r["validation_f1"])) != (threshold, val_f1):
                        raise ValueError("Cutoff mismatch")
                    if (int(r["steps"]), int(r["percent"]), r["model"], r["batch_sha256"]) != (
                            step, p, name, meta["schedules"][str(p)]):
                        raise ValueError("Mismatched optimization schedule")
                stored.append({k: params[k] for k in params.files if k not in ("validation", "val_ap_history")})
            runs += records
    net = base.make_model([name], 16, [int(r["seed"]) for r in runs], 138 if name=="mlp_full" else 258)
    with torch.no_grad():
        for k, par in net.named_parameters():
            par.copy_(torch.as_tensor(np.concatenate([s[k] for s in stored])))
    return net.eval().to(args.device), runs


def test_features(images, test, ids, view):
    kind, level, rep = view
    if kind == "gaussian":
        patches = base.patches_for(images, test, f"gaussian_{level:.2f}", rep)
    else:
        changed = images.copy()
        for i in ids:
            changed[i] = exp.other.corrupt(images[i], *view, int(i))
        patches = base.patches_for(changed, test)
    return exp.features(patches)


def evaluate(args):
    out = args.output
    meta = json.loads((out/"protocol.json").read_text(encoding="utf-8"))
    if meta["status"] != "trained" or meta["source_hash"] != base.sha256(exp.__file__):
        raise ValueError("Expected a fresh, completed training run")
    if meta["views_module_hash"] != base.sha256(exp.other.__file__):
        raise ValueError("Corruption definitions have changed")
    _, data, images, _ = exp.previous.load_data(args)
    subsets = exp.nested_subsets(data["train"]["ids"])
    for ratio, groups in subsets.items():
        np.testing.assert_array_equal(groups, meta["cohorts"][str(ratio)])
    banks = [restore(args, meta, name, data["val"]["labels"]) for name in exp.MODELS]
    runs = [rec for _, rows in banks for rec in rows]
    cutoffs = np.array([float(r["threshold"]) for r in runs])[:, None, None]
    test = data["test"]
    ids, inverse = np.unique(test["ids"], return_inverse=True)
    index = np.stack([np.flatnonzero(inverse == i) for i in range(len(ids))])
    labels = test["labels"][index]
    schedule = test_schedule(meta["repeats"])
    if meta["smoke"]:
        schedule = [v for v in schedule if v[2] in (0, meta["repeats"][0]) and v[1] in (0, .03, .08, .15, .9)]
    counts, aps = [], []
    start = time.perf_counter()
    for j, view in enumerate(schedule, 1):
        x = test_features(images, test, ids, view)
        outputs = []
        for name, (net, rows) in zip(exp.MODELS, banks):
            vx = torch.as_tensor(x[name][None], device=args.device)
            # Batched across runs, never across examples with different noise.
            batch = min(256, max(8, 24576//len(rows))) if name=="full" else 256
            outputs.append(base.scores(net, vx, len(rows), batch))
        probs = np.concatenate(outputs)
        if not np.isfinite(probs).all():
            raise ValueError("Invalid scores")
        positive = probs[:, index] >= cutoffs
        counts.append(np.stack(((positive*labels).sum(-1), positive.sum(-1)), axis=-1).astype(np.uint8))
        aps.append([base.average_precision_score(test["labels"], p) for p in probs])
        if j == 1 or j % 20 == 0 or j == len(schedule):
            print(f"View {j}/{len(schedule)}: {view}; {time.perf_counter()-start:.1f}s", flush=True)
    np.savez_compressed(out/"test.npz", counts=np.stack(counts), positives=labels.sum(1),
                        image_ids=ids, ap=np.stack(aps))
    base.write_csv(out/"checkpoints.csv", runs)
    meta.update(status="complete", views=schedule, eval_hash=base.sha256(__file__),
                eval_device=args.device, records=len(runs)*len(schedule), fitted_models=len(runs)//len(meta["steps"]),
                layout="counts[view, checkpoints.csv row, image, (true positives, predicted positives)]; ap[view, row]")
    base.write_json(out/"protocol.json", meta)


if __name__ == "__main__":
    evaluate(exp.options(__doc__))
