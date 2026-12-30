"""Train the models of the main comparison or of the ablation study.

One file per variant, seed and fold is written to --out. Finished files are skipped, so the
script can be restarted. After the last run the files are merged into --out/<study>_predictions.npz.
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from maskfuse.data import N_FOLDS, Boas  # noqa: E402
from maskfuse.engine import EPOCHS, gate_values, predict, train  # noqa: E402
from maskfuse.models import ABLATION, MAIN  # noqa: E402

LOSS = {"no_motion": (0.0, 1.0), "no_pulse": (1.0, 0.0), "no_side": (0.0, 0.0)}


def to_uint8(p):
    return (p * 255).round().astype(np.uint8)


def merge(study, out, data):
    merged, parts = {}, {}
    for path in sorted(glob.glob(os.path.join(out, study, "*.npz"))):
        seed = os.path.basename(path)[:-4].split("-")[1]
        with np.load(path) as z:
            for key in z.files:
                parts.setdefault(key, {})[seed] = z[key].astype(np.float32)
    for key, by_seed in parts.items():
        kind, name, night = key.split("|")
        mean = sum(by_seed.values()) / len(by_seed)
        if kind == "gate":
            merged[key] = mean.round().astype(np.uint8)
            continue
        merged[key] = mean.argmax(1).astype(np.uint8)
        if kind == "test" and "@" not in name:
            for seed, p in by_seed.items():
                merged[f"seed{seed}|{name}|{night}"] = p.argmax(1).astype(np.uint8)
    if "side_only" in {k.split("|")[1] for k in parts} and "eeg_only" in {k.split("|")[1] for k in parts}:
        for night in {k.split("|")[2] for k in parts}:          # late fusion: average of the two probabilities
            eeg, side = (sum(parts[f"test|{v}|{night}"].values()) / len(parts[f"test|{v}|{night}"])
                         for v in ("eeg_only", "side_only"))
            has_side = data.meta[night]["hm"] or data.meta[night]["hp"]
            merged[f"test|late_fusion|{night}"] = (eeg.round() + side.round() if has_side else eeg).argmax(1).astype(np.uint8)
    if study == "main":
        for fold in range(N_FOLDS):
            merged.update({f"fold|{s}": np.uint8(fold) for s in data.split(fold)[2]})
    path = os.path.join(out, f"{study}_predictions.npz")
    np.savez_compressed(path, **merged)
    print("written:", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study", choices=("main", "ablation"))
    ap.add_argument("--data", default="boas")
    ap.add_argument("--npz", default="npz")
    ap.add_argument("--out", default="results")
    ap.add_argument("--variants", nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, a.study), exist_ok=True)
    data = Boas(a.data, a.npz)
    for seed in a.seeds:
        for fold in a.folds:
            for v in a.variants or (MAIN if a.study == "main" else ABLATION):
                path = os.path.join(a.out, a.study, f"{v}-{seed}-{fold}.npz")
                if os.path.exists(path):
                    continue
                net, val, test, _ = train(v, data, fold, seed, a.device, a.epochs)
                result = {f"test|{v}|{s}": to_uint8(p) for s, p in test.items()}
                if a.study == "main":
                    result.update({f"val{fold}|{v}|{s}": to_uint8(p) for s, p in val.items()})
                else:
                    if v in ("maskfuse", "no_sensor_dropout"):
                        for name, sensors in LOSS.items():
                            p = predict(net, data, test, a.device, sensors)
                            result.update({f"test|{v}@{name}|{s}": to_uint8(q) for s, q in p.items()})
                    if v in ("maskfuse", "eeg_only"):
                        p = predict(net, data, test, a.device, drop_second_eeg=True)
                        result.update({f"test|{v}@one_eeg|{s}": to_uint8(q) for s, q in p.items()})
                    if v == "maskfuse":
                        result.update({f"gate|{v}|{s}": to_uint8(g)
                                       for s, g in gate_values(net, data, test, a.device).items()})
                np.savez_compressed(path + ".tmp.npz", **result)
                os.replace(path + ".tmp.npz", path)
    merge(a.study, a.out, data)
