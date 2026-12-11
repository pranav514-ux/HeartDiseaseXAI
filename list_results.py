
from pathlib import Path
import pandas as pd

project = Path(__file__).resolve().parent
results = project / "results"
output = results / "results_inventory.csv"

records = []

for folder in ["models", "tables", "xai", "reports"]:
    directory = results / folder

    if not directory.exists():
        continue

    for file in sorted(directory.iterdir()):
        if file.is_file() and file != output:
            records.append({
                "category": folder,
                "filename": file.name,
                "size_kb": round(file.stat().st_size / 1024, 2)
            })

df = pd.DataFrame(records)
df.to_csv(output, index=False)

print(df.to_string(index=False))
print(f"\nInventory saved to: {output}")
print(f"Total files listed: {len(df)}")
