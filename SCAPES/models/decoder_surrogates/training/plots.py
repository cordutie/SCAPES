"""Figures of a training run: curves.png (losses, gradient norms, validation) and val_files.png (one line per file)."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# reference lines of val_mrstft, measured on microtex training atoms
REFERENCES = [(1.44, "floor (stock 1 vs 0)", "#555555"), (1.65, "stock decoder", "#1b9e77"),
              (4.15, "unrelated atom", "#d95f02")]
COLOURS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]
WORST = 5


# the rows of a csv file of the run, as lists of floats where possible (empty when the file does not exist)
def read_rows(path):
    if not Path(path).exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# a column of rows as floats, skipping the empty cells
def column(rows, name):
    pairs = [(float(r["step"]), float(r[name])) for r in rows if r.get(name, "") not in ("", None)]
    return [p[0] for p in pairs], [p[1] for p in pairs]


# curves.png: loss terms and gradient norms against step, and val_mrstft with the reference lines
def plot_curves(run, history, val):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    ax = axes[0]
    for name, colour in (("loss", "#000000"), ("sc", "#e41a1c"), ("logmag", "#377eb8"), ("mel", "#4daf4a")):
        x, y = column(history, name)
        if x:
            ax.plot(x, y, label=name, color=colour, lw=1)
    ax.set_title("training loss terms")
    ax.set_xlabel("step")
    ax.legend()
    ax = axes[1]
    x, y = column(history, "grad_norm")
    if x:
        ax.plot(x, y, color="#984ea3", lw=1, label="generator")
    x, y = column(history, "grad_norm_d")
    if x:
        ax.plot(x, y, color="#ff7f00", lw=1, label="discriminators")
    ax.set_title("gradient norms")
    ax.set_xlabel("step")
    ax.legend()
    ax = axes[2]
    x, y = column(val, "val_mrstft")
    if x:
        ax.plot(x, y, marker="o", color="#000000", label="val_mrstft")
    for value, label, colour in REFERENCES:
        ax.axhline(value, color=colour, ls="--", lw=1, label=label)
    ax.set_title("validation, measured on microtex training atoms")
    ax.set_xlabel("step")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run / "curves.png", dpi=110)
    plt.close(fig)


# val_files.png: one grey line per file, the five worst at the last validation in distinct colours and named
def plot_files(run, files):
    fig, ax = plt.subplots(figsize=(10, 5))
    by_file = {}
    for r in files:
        by_file.setdefault(r["file"], []).append((float(r["step"]), float(r["val_mrstft"])))
    last = {name: pts[-1][1] for name, pts in by_file.items() if pts}
    worst = sorted(last, key=last.get, reverse=True)[:WORST]
    for name, pts in by_file.items():
        if name not in worst:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color="#bbbbbb", lw=0.6)
    for colour, name in zip(COLOURS, worst):
        pts = by_file[name]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=colour, lw=1.4, label=Path(name).name)
    ax.set_title(f"val_mrstft per file (grey: the others; {len(by_file)} files)")
    ax.set_xlabel("step")
    ax.set_ylabel("val_mrstft")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run / "val_files.png", dpi=110)
    plt.close(fig)


# writes both figures of a run folder
def make_plots(run):
    run = Path(run)
    history = read_rows(run / "history.csv")
    val = read_rows(run / "val.csv")
    files = read_rows(run / "val_files.csv")
    plot_curves(run, history, val)
    if files:
        plot_files(run, files)


def main():
    p = argparse.ArgumentParser(description="Figures of a training run.")
    p.add_argument("--run", required=True)
    args = p.parse_args()
    make_plots(args.run)


if __name__ == "__main__":
    main()
