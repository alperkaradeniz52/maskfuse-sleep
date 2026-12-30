"""Tables 3-5 and the additional checks of Sections 3.1 and 3.2, from saved predictions."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from maskfuse.metrics import N_BOOT, NAMES, Evaluation, interval, scores  # noqa: E402
MAIN = ("eeg_only", "concat", "maskfuse", "epoch_gate")

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--data", default="boas")
ap.add_argument("--predictions", default="predictions/main_predictions.npz")
a = ap.parse_args()
ev = Evaluation(a.data)
with np.load(a.predictions) as z:
    raw = {k: z[k] for k in z.files}
stages = {v: {s: raw[f"test|{v}|{s}"] for s in ev.nights} for v in MAIN}
stages["published"] = ev.published


def table(title, **kw):
    print(f"\n== {title}\n{'model':12s}" + " ".join(f"{n:>21s}" for n in NAMES[:3]) + "  " + " ".join(f"{n:>6s}" for n in NAMES[3:]))
    res = {v: ev.point_and_boot(p, **kw) for v, p in stages.items()}
    for v, (e, b) in res.items():
        lo, hi = interval(b)
        print(f"{v:12s}" + " ".join(f"{e[i]:.3f} ({lo[i]:.3f}-{hi[i]:.3f})".rjust(21) for i in range(3)) + "  "
              + " ".join(f"{x:6.3f}" for x in e[3:]))
    for other in ("eeg_only", "published", "epoch_gate"):
        e, d = res["maskfuse"][0] - res[other][0], res["maskfuse"][1] - res[other][1]
        lo, hi = interval(d)
        print(f"maskfuse - {other:10s} " + " | ".join(f"{NAMES[i]} {e[i]:+.3f} [{lo[i]:+.3f}, {hi[i]:+.3f}]" for i in range(8)))


table("Main comparison: 114,890 epochs")
table("94 nights with all sensors", full_only=True)
table("All labeled epochs (an epoch without a published stage counts as an error)", artifacts=True)

print("\n== Validation kappa (pooled over folds) and choice of the model inside each fold")
fusion = [v for v in MAIN if v != "eeg_only"]
total, chosen = {v: 0 for v in (*MAIN, "published")}, {}
for fold in range(5):
    nights = [k.split("|")[2] for k in raw if k.startswith(f"val{fold}|maskfuse|")]
    c = {}
    for v in total:
        c[v] = np.zeros((5, 6))
        for s in nights:
            p = ev.published[s] if v == "published" else raw[f"val{fold}|{v}|{s}"]
            keep = (ev.y[s] >= 0) & (ev.published[s] >= 0)
            c[v] += np.bincount(ev.y[s][keep] * 6 + p[keep], minlength=30).reshape(5, 6)
        total[v] = total[v] + c[v]
    chosen[fold] = max(fusion, key=lambda v: scores(c[v])[0])
print({v: round(float(scores(c)[0]), 3) for v, c in total.items()}, chosen)
fold_of = {k.split("|")[1]: int(raw[k]) for k in raw if k.startswith("fold|")}
nested = {s: stages[chosen[fold_of[s]]][s] for s in ev.nights}
e, b = ev.point_and_boot(nested)
print(f"model chosen inside each fold: kappa {e[0]:.3f}")
for other in ("eeg_only", "published"):
    eo, bo = ev.point_and_boot(stages[other])
    print(f"  minus {other}: {e[0] - eo[0]:+.3f} [{interval(b - bo)[0][0]:+.3f}, {interval(b - bo)[1][0]:+.3f}]")

print("\n== Single networks (kappa per seed)")
for v in MAIN:
    print(v, [round(float(scores(ev.confusion({s: raw[f'seed{q}|{v}|{s}'] for s in ev.nights}).sum(0))[0]), 3) for q in range(3)])


def night_kappa(p):
    out = []
    for s in ev.nights:
        keep = (ev.y[s] >= 0) & (ev.published[s] >= 0)
        out.append(scores(np.bincount(ev.y[s][keep] * 6 + p[s][keep], minlength=30).reshape(5, 6))[0])
    return np.array(out)


k, ke = night_kappa(stages["maskfuse"]), night_kappa(stages["eeg_only"])
print("\n== Kappa per night: median %.3f, quartiles %.3f-%.3f, better than the backbone on %.0f%% of nights"
      % (np.median(k), *np.percentile(k, [25, 75]), 100 * np.mean(k > ke)))

print("\n== Women and men (descriptive)")
rng, boot = np.random.default_rng(42), {}
conf = {v: ev.confusion(stages[v]) for v in ("maskfuse", "eeg_only")}
for g in "FM":
    idx = np.where(ev.sex == g)[0]
    w = np.stack([np.bincount(rng.choice(idx, len(idx)), minlength=ev.n_people) for _ in range(N_BOOT)])
    e = {v: scores(c[idx].sum(0))[0] for v, c in conf.items()}
    b = {v: np.array([scores(np.tensordot(x, c, 1))[0] for x in w]) for v, c in conf.items()}
    boot[g] = b["maskfuse"]
    print(g, f"kappa {e['maskfuse']:.3f} {interval(b['maskfuse']).round(3)}",
          f"gain {e['maskfuse'] - e['eeg_only']:+.3f} {interval(b['maskfuse'] - b['eeg_only']).round(3)}")
print("difference", interval(boot["F"] - boot["M"]).round(3))
