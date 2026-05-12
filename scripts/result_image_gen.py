"""
Render the class-wise Pearson comparison CSV as a table image.
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CSV_PATH = ROOT / "outputs" / "reports" / "table_classwise_pearson_comparison.csv"
OUT_PATH = ROOT / "outputs" / "reports" / "table_classwise_pearson_comparison.png"

print(f"CWD    : {Path.cwd()}", flush=True)
print(f"SCRIPT : {__file__}", flush=True)
print(f"CSV    : {CSV_PATH}  exists={CSV_PATH.exists()}", flush=True)
print(f"OUT    : {OUT_PATH}", flush=True)

assert CSV_PATH.exists(), f"CSV not found at {CSV_PATH}"

df = pd.read_csv(CSV_PATH)
print(f"Rows read: {len(df)}", flush=True)

pretty = {
    "class_I_single_stranded":  "Class I - Single-stranded",
    "class_II_duplex":          "Class II - Duplex",
    "class_III_tRNA":           "Class III - tRNA",
    "class_IV_loop":            "Class IV - Loop",
    "class_V_small_fragment":   "Class V - Small fragment",
    "class_VI_misc":            "Class VI - Miscellaneous",
}
df["group"] = df["group"].map(pretty).fillna(df["group"])

df = df.drop(columns=["pearson_baseline_full_features"])

num_cols = [
    "pearson_feature_selected",
    "pearson_tuned_selected_features",
]
df[num_cols] = df[num_cols].round(3)

display_df = df.rename(columns={
    "group": "RNA Class",
    "pearson_feature_selected":       "After feature selection",
    "pearson_tuned_selected_features":"Tuned + selected",
})

n_rows = len(display_df)
fig, ax = plt.subplots(figsize=(11, 0.6 * (n_rows + 1) + 1.0))
ax.axis("off")

table = ax.table(
    cellText=display_df.values,
    colLabels=display_df.columns,
    loc="center",
    cellLoc="center",
)
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.0, 1.6)

for j in range(len(display_df.columns)):
    c = table[0, j]
    c.set_facecolor("#1f4e79")
    c.set_text_props(color="white", weight="bold")

for i in range(1, n_rows + 1):
    for j in range(len(display_df.columns)):
        if i % 2 == 0:
            table[i, j].set_facecolor("#f2f2f2")

for i in range(1, n_rows + 1):
    row_vals = display_df.iloc[i - 1, 1:].values.astype(float)
    best_j = 1 + int(row_vals.argmax())
    table[i, best_j].set_text_props(weight="bold", color="#1f4e79")

plt.title("Class-wise Pearson Correlation Across Stages", pad=16, fontsize=13, weight="bold")

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"DONE: wrote {OUT_PATH}  ({OUT_PATH.stat().st_size // 1024} KB)", flush=True)
