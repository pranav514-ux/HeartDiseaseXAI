
from pathlib import Path
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.drawing.image import Image as XLImage
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
REPORTS = RESULTS / "reports"
XAI = RESULTS / "xai"
OUTPUT = REPORTS / "Supervisor_Results_Presentation.xlsx"
REPORTS.mkdir(parents=True, exist_ok=True)

wb = Workbook()
intro = wb.active
intro.title = "START HERE"

intro.append(["HEART DISEASE XAI — SUPERVISOR RESULTS"])
intro.append(["Purpose", "Model evaluation, tuning and explainability results"])
intro.append(["Dataset 1", "918 records; 11 input features; target excluded from inputs"])
intro.append(["Baseline", "Initial model performance before hyperparameter tuning"])
intro.append(["Tuned", "Model after selecting parameters using cross-validation"])
intro.append(["PFI", "Permutation Feature Importance: impact of shuffling a feature"])
intro.append(["Counterfactual", "Feature change that flips a model prediction"])
intro.append(["Important", "Research prototype; not clinically validated"])

def style_sheet(ws):
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="244062")
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    ws.row_dimensions[1].height = 30
    for col in ws.columns:
        letter = get_column_letter(col[0].column)
        max_len = max(
            (len(str(c.value or "")) for c in col[:100]),
            default=12
        )
        ws.column_dimensions[letter].width = min(max(max_len + 2, 12), 36)

def add_csv_sheet(path, title):
    if not path.exists():
        print("Not found:", path.relative_to(ROOT))
        return
    df = pd.read_csv(path)
    ws = wb.create_sheet(title[:31])
    ws.append(list(df.columns))
    for row in df.itertuples(index=False, name=None):
        ws.append([
            None if pd.isna(v) else
            v.item() if hasattr(v, "item") else v
            for v in row
        ])
    style_sheet(ws)
    print(f"Added {path.name}: {len(df)} rows")

# Model performance and tuning
for filename, title in [
    ("baseline_model_results.csv", "Baseline Metrics"),
    ("tuned_model_results.csv", "Tuned Metrics"),
    ("xgboost_baseline_results.csv", "XGB Baseline"),
    ("xgboost_tuned_results.csv", "XGB Tuned"),
    ("supervisor_model_results.csv", "Combined Metrics"),
]:
    add_csv_sheet(RESULTS / "tables" / filename, title)

# Explainability and counterfactual CSVs
for path in sorted(XAI.glob("*.csv")):
    if any(word in path.name.lower()
           for word in ["pfi", "permutation", "counterfactual"]):
        title = path.stem.replace("dataset1_", "").replace(
            "dataset2_", ""
        ).replace("dataset_", "")
        add_csv_sheet(path, title[:31])

# Graph gallery: embed existing PNGs
pngs = sorted(XAI.glob("*.png"))
if pngs:
    ws = wb.create_sheet("Graph Gallery")
    ws["A1"] = "EXPLAINABILITY GRAPHS"
    ws["A1"].font = Font(bold=True, size=16)
    row = 3
    for path in pngs:
        ws.cell(row=row, column=1, value=path.name)
        ws.cell(row=row, column=1).font = Font(bold=True)
        try:
            img = XLImage(str(path))
            img.width = min(img.width, 700)
            img.height = min(img.height, 420)
            ws.add_image(img, f"A{row + 1}")
            row += max(24, int(img.height / 20) + 4)
        except Exception as exc:
            ws.cell(row=row + 1, column=1,
                    value=f"Could not embed: {exc}")
            row += 3
    ws.column_dimensions["A"].width = 60

wb.save(OUTPUT)
print("\nSUPERVISOR WORKBOOK CREATED")
print(OUTPUT)
print("Sheets:", ", ".join(wb.sheetnames))
