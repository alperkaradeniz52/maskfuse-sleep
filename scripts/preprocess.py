import argparse
import os
import sys

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from maskfuse.preprocess import process_night  # noqa: E402

ap = argparse.ArgumentParser(description="Preprocess the BOAS headband recordings.")
ap.add_argument("--data", default="boas")
ap.add_argument("--out", default="npz")
ap.add_argument("--jobs", type=int, default=4)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
nights = pd.read_csv(os.path.join(a.data, "participants.tsv"), sep="\t").participant_id
done = Parallel(a.jobs)(delayed(process_night)(a.data, s, a.out) for s in nights)
print(f"{len(done)} nights, {sum(d[1] for d in done)} epochs, "
      f"{sum(d[2] for d in done)} with motion, {sum(d[3] for d in done)} with pulse")
