
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results" / "tables"
REPORTS = ROOT / "results" / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

files = [
    "baseline_model_results.csv",
    "tuned_model_results.csv",
    "xgboost_baseline_results.csv",
    "xgboost_tuned_results.csv",
]

frames = []

for filename in files:
    path = TABLES / filename
    if path.exists():
        df = pd.read_csv(path)
        df.insert(0, "Source_File", filename)
        frames.append(df)
        print(f"Loaded: {filename} ({len(df)} rows)")
    else:
        print(f"Not found: {filename}")

if not frames:
    raise RuntimeError("No results files were found.")

output = REPORTS / "supervisor_model_results.csv"
pd.concat(frames, ignore_index=True, sort=False).to_csv(
    output, index=False
)

print("\nSUPERVISOR RESULTS REPORT CREATED")
print(f"Output: {output}")
print(f"Total result rows: {sum(len(df) for df in frames)}")
