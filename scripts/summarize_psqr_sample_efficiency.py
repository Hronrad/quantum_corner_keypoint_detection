"""Compute severity-averaged F1/AP, paired differences and all bracketed crossings."""
import argparse
import json
from pathlib import Path
import numpy as np
import eval_psqr_sample_efficiency as ev
from run_multiscale_psqr_gaussian import read_csv, plt

exp, base = ev.exp, ev.base
KINDS = ("gaussian", "impulse", "shot", "speckle", "blur", "clean")
LABELS = ("Gaussian noise", "Salt and pepper", "Poisson shot noise", "Multiplicative speckle",
          "Gaussian blur", "Clean reference")
PCTS = exp.RATIOS


def integration_weights(views):
    """Each row defines a normalized trapezoid, sharing the unperturbed first view."""
    w = np.zeros((len(KINDS), len(views)))
    w[-1, 0] = 1.
    for i, kind in enumerate(KINDS[:-1]):
        grid = exp.LEVELS[kind]
        widths = np.diff(grid)/(2*(grid[-1]-grid[0]))
        coeff = np.r_[0., widths] + np.r_[widths, 0.]
        for level, a in zip(grid, coeff):
            ids = [0] if not level else [j for j, v in enumerate(views) if v[:2] == (kind, level)]
            if len(ids) != (1 if not level or kind=="blur" else 3):
                raise ValueError("Missing or duplicated view")
            w[i, ids] = a/len(ids)
    np.testing.assert_allclose(w.sum(1), 1.)
    return w


def crossings(ratios, deltas):
    """No extrapolation or forced single crossing; positives favor PSQR."""
    result = []
    for i, (x, y) in enumerate(zip(ratios, deltas)):
        if y == 0:
            result.append(dict(left=x, right=x, estimate=x, direction="tie"))
        elif i and y*deltas[i-1] < 0:
            left, prev = ratios[i-1], deltas[i-1]
            result.append(dict(left=left, right=x, estimate=left+(x-left)*prev/(prev-y),
                               direction="PSQR to MLP" if y < 0 else "MLP to PSQR"))
    return result


def bootstrap(weights, tp, denominator, n=1000):
    """Resample test images jointly across levels, seeds, cohorts and models."""
    m = tp.shape[-1]
    draws = np.random.default_rng(9147).multinomial(m, np.ones(m)/m, size=n)
    # Flatten (view, checkpoint) for BLAS; small chunks keep RAM bounded.
    a = tp.reshape(-1, m)
    b = denominator.reshape(-1, m)
    result = []
    for block in np.array_split(draws, 20):
        num = a @ block.T
        num /= b @ block.T
        result.append((weights @ num.reshape(len(a)//tp.shape[1], -1)).reshape(len(weights), tp.shape[1], -1))
    return np.concatenate(result, axis=2)


def summarize(out):
    meta = json.loads((out/"protocol.json").read_text(encoding="utf-8"))
    if meta["status"] != "complete" or meta["smoke"]:
        raise ValueError("Complete the full experiment first")
    rows = read_csv(out/"checkpoints.csv")
    views = ev.test_schedule(meta["repeats"])
    assert views == list(map(tuple, meta["views"]))
    assert len(rows)*len(views) == meta["records"]
    expected = [(name, step, p, c, seed) for name in exp.MODELS for step in exp.STEPS
                for p in PCTS for c in range(1, len(meta["cohorts"][str(p)])+1) for seed in meta["seeds"]]
    assert [(r["model"], int(r["steps"]), int(r["percent"]), int(r["cohort"]), int(r["seed"]))
            for r in rows] == expected
    with np.load(out/"test.npz") as a:
        tp, pos = np.moveaxis(a["counts"].astype(float), -1, 0)
        positives, ap = a["positives"], a["ap"]
    assert tp.shape == (len(views), len(rows), 60) and ap.shape == tp.shape[:2]
    assert np.all(tp <= positives) and np.all(tp <= pos) and np.all(pos-tp <= 25-positives)
    assert np.isfinite(ap).all()
    den = pos + positives
    f1 = 2*tp.sum(-1)/den.sum(-1)
    weights = integration_weights(views)
    boot = bootstrap(weights, 2*tp, den)
    scores, aps = weights @ f1, weights @ ap
    summary, cohorts, levels, individual, pairs = [], [], [], [], []
    for step in exp.STEPS:
        for p in PCTS:
            ng = len(meta["cohorts"][str(p)])
            idx = np.array([i for i, key in enumerate(expected) if key[1:3] == (step, p)]).reshape(2, ng, -1)
            assert idx.shape[-1] == len(meta["seeds"])
            common = dict(steps=step, percent=p, images=180*p//100, patches=4500*p//100)
            for k, kind in enumerate(KINDS):
                s, a = scores[k, idx], aps[k, idx]
                mean_f1, mean_ap = s.mean((1, 2)), a.mean((1, 2))
                delta = s[0]-s[1]
                ci = np.quantile((boot[k, idx[0]]-boot[k, idx[1]]).mean((0,1)), [.025, .975])
                summary.append(dict(**common, kind=kind, psqr=mean_f1[0], mlp=mean_f1[1],
                                    difference=delta.mean(), low=ci[0], high=ci[1],
                                    groups=ng, group_wins=int((delta.mean(1)>0).sum()),
                                    seed_pair_wins=int((delta>0).sum()), pairs=delta.size,
                                    psqr_ap=mean_ap[0], mlp_ap=mean_ap[1]))
                for g in range(ng):
                    cohorts.append(dict(**common, kind=kind, cohort=g+1, psqr=s[0,g].mean(),
                                        mlp=s[1,g].mean(), difference=delta[g].mean()))
                    for j, seed in enumerate(meta["seeds"]):
                        individual.append(dict(**common, kind=kind, cohort=g+1, seed=seed,
                                               psqr=s[0,g,j], mlp=s[1,g,j], difference=delta[g,j],
                                               psqr_ap=a[0,g,j], mlp_ap=a[1,g,j]))
            for kind, grid in exp.LEVELS.items():
                for level in grid:
                    selected = [j for j,v in enumerate(views) if v[:2]==(kind,level)] if level else [0]
                    ps, mlp = f1[selected].mean(0)[idx].mean((1, 2))
                    levels.append(dict(**common, kind=kind, severity=level, psqr=ps, mlp=mlp,
                                       difference=ps-mlp))
        for kind in KINDS:
            group = [r for r in summary if r["steps"] == step and r["kind"] == kind]
            roots = crossings(PCTS, [r["difference"] for r in group])
            for root in roots or [dict(left="", right="", estimate="", direction="no crossing")]:
                pairs.append(dict(steps=step, kind=kind, **root))
    for name, entries in [("summary", summary), ("cohorts", cohorts), ("seeds", individual),
                          ("levels", levels), ("crossings", pairs)]:
        base.write_csv(out/f"{name}.csv", entries)
    print(f"Audited {meta['records']} scores and {len(summary)} learning curve points.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=exp.OUT)
    summarize(parser.parse_args().output)
