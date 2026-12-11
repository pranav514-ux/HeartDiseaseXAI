
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
SHAP_DIR = BASE / "results" / "xai" / "shap"

DISPLAY_NAMES = {
    "slope": "ST Segment Slope",
    "cp": "Chest Pain Type",
    "chol": "Cholesterol",
    "exang": "Exercise-Induced Angina",
    "thalach": "Maximum Heart Rate",
    "oldpeak": "ST Depression",
    "sex": "Sex",
    "fbs": "Fasting Blood Sugar",
    "age": "Age",
    "trestbps": "Resting Blood Pressure",
    "restecg": "Resting ECG",
}

# Feature order from top to bottom in the original Summary Plot.
SUMMARY_ORDER = [
    "slope", "cp", "chol", "exang", "thalach",
    "oldpeak", "sex", "fbs", "age", "trestbps", "restecg"
]

# Detected original label boundaries.
LABEL_ROWS = [
    (94, 127),
    (176, 202),
    (246, 272),
    (328, 354),
    (397, 423),
    (472, 505),
    (556, 575),
    (624, 650),
    (706, 732),
    (775, 808),
    (853, 884),
]

def get_font(size=14):
    candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]

    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)

    return ImageFont.load_default()


def update_summary_preview():

    original = SHAP_DIR / "shap_summary.png"
    output = SHAP_DIR / "shap_summary_labels_preview_v2.png"

    image = Image.open(original).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = get_font(14)

    # Cover only the original feature-name column.
    left = 0
    right = 178

    for feature, (top, bottom) in zip(SUMMARY_ORDER, LABEL_ROWS):

        center_y = (top + bottom) // 2

        draw.rectangle(
            (left, top - 3, right, bottom + 3),
            fill="white"
        )

        label = DISPLAY_NAMES[feature]

        # Right-align labels so they line up neatly.
        draw.text(
            (right - 5, center_y),
            label,
            fill=(35, 45, 60),
            font=font,
            anchor="rm"
        )

    image.save(output)

    print("New Summary Plot preview created:")
    print(output)
    print("Original SHAP graph was not modified.")


if __name__ == "__main__":
    update_summary_preview()
