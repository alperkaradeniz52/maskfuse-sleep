"""Tables 6 and 7, loss of one EEG channel and gate values, from saved predictions."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from maskfuse.metrics import N_BOOT, Evaluation, holm, interval  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--data", default="boas")
ap.add_argument("--predictions", default="predictions/ablation_predictions.npz")
a = ap.parse_args()
ev = Evaluation(a.data)
with np.load(a.predictions) as z:
    raw = {k: z[k] for k in z.files}
names = sorted({k.split("|")[1] for k in raw if k.startswith("test|")})
stages = {v: {s: raw[f"test|{v}|{s}"] for s in ev.nights} for v in names}
stages["published"] = ev.published
FAMILIES = {"sensors": ("eeg_motion", "eeg_pulse", "eeg_only", "side_only"), "design": ("no_gate", "no_sensor_dropout"),
            "other models": ("eeg_only_matched", "late_fusion", "tinysleepnet", "published")}

for full in (False, True):
    res = {v: ev.point_and_boot(p, full_only=full) for v, p in stages.items()}
    full_model = res["maskfuse"]
    print(f"\n== {'94 nights with all sensors' if full else '128 nights'}: full model kappa {full_model[0][0]:.3f}")
    for family, members in FAMILIES.items():
        rows = []
        for v in members:
            d = (full_model[1] - res[v][1])[:, 0]
            p = min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (N_BOOT + 1))
            rows.append((v, res[v][0][0], full_model[0][0] - res[v][0][0], *interval(d), p))
        print(f"[{family}]")
        for (v, k, d, lo, hi, _), p in zip(rows, holm(np.array([r[-1] for r in rows]))):
            print(f"  {v:18s} kappa {k:.3f}  difference {d:.3f} [{lo:.3f}, {hi:.3f}]  p(Holm) {p:.3f}")

print("\n== Sensor loss at test time (94 nights), difference from the EEG backbone")
reference = res["eeg_only"]
for model in ("maskfuse", "no_sensor_dropout"):
    for loss in ("", "@no_pulse", "@no_motion", "@no_side"):
        e, b = res[model + loss]
        lo, hi = interval((b - reference[1])[:, 0])
        print(f"  {model + loss:28s} kappa {e[0]:.3f}  {e[0] - reference[0][0]:+.3f} [{lo:+.4f}, {hi:+.4f}]")
g, e = res["maskfuse@one_eeg"], res["eeg_only@one_eeg"]
lo, hi = interval((g[1] - e[1])[:, 0])
print(f"  one EEG channel: maskfuse {g[0][0]:.3f}, backbone {e[0][0]:.3f}, {g[0][0] - e[0][0]:+.3f} [{lo:+.3f}, {hi:+.3f}]")

nights = [s for s in ev.nights if ev.full[s]]
gate = np.concatenate([raw[f"gate|maskfuse|{s}"] for s in nights]) / 255
y, pub = (np.concatenate([d[s] for s in nights]) for d in (ev.y, ev.published))
print(f"\n== Mean gate: artifact epochs {gate[(pub < 0) & (y >= 0)].mean():.2f}, clean epochs {gate[(pub >= 0) & (y >= 0)].mean():.2f}")
