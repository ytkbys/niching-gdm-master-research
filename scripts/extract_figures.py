"""Extract PNG figures embedded in the demo notebook into docs/images/."""
import base64
import json
from pathlib import Path

NOTEBOOK = Path("experiments/gdm_demo.ipynb")
OUT_DIR = Path("docs/images")

# セル番号 → 出力ファイル名
FIGURES = {
    7: "experiment_b_sensitivity.png",
    12: "experiment_c_diversity_over_generations.png",
    17: "experiment_d_contour.png",
}

OUT_DIR.mkdir(parents=True, exist_ok=True)
cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
for index, name in FIGURES.items():
    for output in cells[index].get("outputs", []):
        png = output.get("data", {}).get("image/png")
        if png:
            (OUT_DIR / name).write_bytes(base64.b64decode(png))
            print("saved", OUT_DIR / name)