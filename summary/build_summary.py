"""Overall EMBC story summary: draws the six-condition test-MAE figure from phase 5/output/results.json and
embeds it (base64) into summary/EchoNet_EMBC_Story_Summary.md, built from summary/summary_template.md.

Usage: python summary/build_summary.py
"""
import base64
import io
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "..", "phase 5", "output", "results.json")))["test"]

ROWS = [("Random single frame", "Random", "1 frame"),
        ("Max-area single frame", "Max", "1 frame"),
        ("Min-area single frame", "Min", "1 frame"),
        ("Extreme-area pair (max + min)", "Pair", "2 frames"),
        ("Full clip, shuffled", "Shuffled", "32 frames"),
        ("Full clip, ordered", "Ordered", "32 frames, in order")]
BLUE, INK, INK2, MUTED, GRID, SURF = "#2a78d6", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"


def figure():
    fig, ax = plt.subplots(figsize=(7.2, 3.6), facecolor=SURF)
    ax.set_facecolor(SURF)
    ys = list(range(len(ROWS)))[::-1]
    for y, (label, key, frames) in zip(ys, ROWS):
        m = R["models"][key]["mae"]
        ax.barh(y, m, height=0.56, color=BLUE, zorder=2)
        ax.text(m + 0.08, y, "{:.2f}".format(m), va="center", fontsize=9, color=INK)
    ax.set_yticks(ys, ["{}\n({})".format(l, f) for l, _, f in ROWS], fontsize=8.5, color=INK2)
    od = R["models"]["Ordered"]["mae"]
    ax.axvline(od, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.set_xlim(0, 8.6)
    ax.set_xlabel("Test EF MAE (EF points, lower is better)", fontsize=9, color=INK2)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title("What the model needs to predict EF (n = {} test videos)".format(R["n"]),
                 fontsize=10, loc="left", color=INK)
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150, facecolor=SURF)
    plt.savefig(os.path.join(HERE, "test_mae_all_conditions.png"), dpi=150, facecolor=SURF)
    plt.close()
    return base64.b64encode(buf.getvalue()).decode()


def main():
    t = open(os.path.join(HERE, "summary_template.md")).read()
    t = t.replace("{{FIGURE}}", "![Test MAE for all six input conditions](data:image/png;base64,{})".format(figure()))
    open(os.path.join(HERE, "EchoNet_EMBC_Story_Summary.md"), "w").write(t)
    print("wrote summary/EchoNet_EMBC_Story_Summary.md")


if __name__ == "__main__":
    main()
