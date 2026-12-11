
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
REPORT_DIR = RESULTS_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

records = []

for csv_file in sorted(RESULTS_DIR.rglob("*.csv")):
    if csv_file.name == "local_results_audit.csv":
        continue

    try:
        df = pd.read_csv(csv_file)
        records.append({
            "file": str(csv_file.relative_to(PROJECT_ROOT)),
            "rows": len(df),
            "columns": len(df.columns),
            "status": "Readable",
            "column_names": ", ".join(df.columns.astype(str)),
        })
    except Exception as exc:
        records.append({
            "file": str(csv_file.relative_to(PROJECT_ROOT)),
            "rows": None,
            "columns": None,
            "status": f"Error: {exc}",
            "column_names": "",
        })

audit = pd.DataFrame(records)
output_file = REPORT_DIR / "local_results_audit.csv"
audit.to_csv(output_file, index=False)

print("RESULTS AUDIT COMPLETE")
print(f"CSV files checked: {len(audit)}")
print(f"Readable files: {(audit['status'] == 'Readable').sum()}")
print(f"Problem files: {(audit['status'] != 'Readable').sum()}")
print(f"Audit saved to: {output_file}")

print("\nFiles checked:")
print(audit[["file", "rows", "columns", "status"]].to_string(index=False))
