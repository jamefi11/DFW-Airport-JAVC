"""Train the delay models and save them for the app.

Run from the project root after activating the virtual environment:
    source .venv/bin/activate
    python scripts/train_models.py
    python scripts/train_models.py --train-start 2023-01 --val-start 2025-10 --test-start 2026-01 --test-end 2026-09

Defaults: learn from 2023-01 to 2025-09, pick thresholds on 2025-10 to 2025-12,
report scores on 2026-01 to the latest month available.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # noqa: E402
from models import data, models  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--train-start", default="2023-01")
p.add_argument("--val-start", default="2025-10")
p.add_argument("--test-start", default="2026-01")
p.add_argument("--test-end", default=None, help="Last test month (default: latest file)")
p.add_argument("--sample", type=int, default=400_000, help="Max flights used to fit each model")
args = p.parse_args()

files = data.list_files()
if not files:
    sys.exit(f"No monthly Parquet files in {data.DATA_DIR}")
test_end = args.test_end or max(files).strftime("%Y-%m")
print(f"Loading {args.train_start} to {test_end} from {data.DATA_DIR}…")
df = data.load_range(args.train_start, test_end)
print(f"{len(df):,} flights loaded.")
res = models.train_all(df, args.train_start, args.val_start, args.test_start, test_end, sample=args.sample)

print("\nTest-period scores:")
table = {m["label"]: m["scores"] for m in res["models"].values()}
import pandas as pd  # noqa: E402
print(pd.DataFrame(table).T.round(3).to_string())
