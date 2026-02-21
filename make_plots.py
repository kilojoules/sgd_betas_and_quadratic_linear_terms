"""
Generate static figures for the SGD beta / penalty parameter study.

Usage:
    pixi run python make_plots.py
"""

import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGDIR = "figures"
RESULTS_DIR = "results"


def load_results():
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, "case_*.json")))
    results = []
    for f in files:
        if "_error" in f:
            continue
        with open(f) as fh:
            results.append(json.load(fh))
    return results


def feasibility_heatmaps(results):
    """Side-by-side feasibility heatmaps (beta1 x beta2) for linear and quadratic."""
    beta1_vals = sorted(set(r["beta1"] for r in results))
    beta2_vals = sorted(set(r["beta2"] for r in results))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    for ax, pen in zip(axes, ["linear", "quadratic"]):
        grid = np.full((len(beta1_vals), len(beta2_vals)), np.nan)
        for i, b1 in enumerate(beta1_vals):
            for j, b2 in enumerate(beta2_vals):
                subset = [r for r in results
                          if r["penalty"] == pen and r["beta1"] == b1 and r["beta2"] == b2]
                if subset:
                    grid[i, j] = sum(1 for r in subset if r["is_feasible"]) / len(subset) * 100

        im = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=100, origin="lower", aspect="auto")
        ax.set_xticks(range(len(beta2_vals)))
        ax.set_xticklabels([str(b) for b in beta2_vals])
        ax.set_yticks(range(len(beta1_vals)))
        ax.set_yticklabels([str(b) for b in beta1_vals])
        ax.set_xlabel("beta2")
        ax.set_ylabel("beta1")
        ax.set_title(f"Feasibility Rate (%) — {pen.capitalize()} Penalty")

        for i in range(len(beta1_vals)):
            for j in range(len(beta2_vals)):
                val = grid[i, j]
                if not np.isnan(val):
                    color = "white" if val < 50 else "black"
                    ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                            fontsize=10, fontweight="bold", color=color)

    fig.colorbar(im, ax=axes, shrink=0.8, label="Feasibility %")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "feasibility_heatmaps.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  feasibility_heatmaps.png")


def aep_heatmaps(results):
    """Side-by-side AEP improvement heatmaps (feasible only)."""
    beta1_vals = sorted(set(r["beta1"] for r in results))
    beta2_vals = sorted(set(r["beta2"] for r in results))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    vmin, vmax = 8, 17  # AEP improvement range

    for ax, pen in zip(axes, ["linear", "quadratic"]):
        grid = np.full((len(beta1_vals), len(beta2_vals)), np.nan)
        for i, b1 in enumerate(beta1_vals):
            for j, b2 in enumerate(beta2_vals):
                subset = [r for r in results
                          if r["penalty"] == pen and r["beta1"] == b1 and r["beta2"] == b2
                          and r["is_feasible"]]
                if subset:
                    grid[i, j] = np.mean([r["aep_improvement_pct"] for r in subset])

        im = ax.imshow(grid, cmap="YlOrRd", vmin=vmin, vmax=vmax,
                        origin="lower", aspect="auto")
        ax.set_xticks(range(len(beta2_vals)))
        ax.set_xticklabels([str(b) for b in beta2_vals])
        ax.set_yticks(range(len(beta1_vals)))
        ax.set_yticklabels([str(b) for b in beta1_vals])
        ax.set_xlabel("beta2")
        ax.set_ylabel("beta1")
        ax.set_title(f"Mean AEP Improvement % — {pen.capitalize()} (feasible only)")

        for i in range(len(beta1_vals)):
            for j in range(len(beta2_vals)):
                val = grid[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                            fontsize=9, fontweight="bold", color="black")

    fig.colorbar(im, ax=axes, shrink=0.8, label="AEP Improvement %")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "aep_heatmaps.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  aep_heatmaps.png")


def matched_pair_bar(results):
    """Bar chart: matched pair feasibility outcomes."""
    lookup = defaultdict(dict)
    for r in results:
        key = (r["farm"], r["beta1"], r["beta2"], r["seed"])
        lookup[key][r["penalty"]] = r

    lin_only = 0
    quad_only = 0
    both_feas = 0
    both_infeas = 0

    for key, pens in lookup.items():
        if "linear" not in pens or "quadratic" not in pens:
            continue
        lf = pens["linear"]["is_feasible"]
        qf = pens["quadratic"]["is_feasible"]
        if lf and not qf:
            lin_only += 1
        elif qf and not lf:
            quad_only += 1
        elif lf and qf:
            both_feas += 1
        else:
            both_infeas += 1

    categories = ["Linear only\nfeasible", "Quadratic only\nfeasible",
                   "Both\nfeasible", "Both\ninfeasible"]
    counts = [lin_only, quad_only, both_feas, both_infeas]
    colors = ["#2196F3", "#FF9800", "#4CAF50", "#9E9E9E"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(categories, counts, color=colors, edgecolor="black", linewidth=0.5)
    for bar, count in zip(bars, counts):
        total = sum(counts)
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                f"{count}\n({count/total*100:.1f}%)",
                ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylabel("Number of Matched Pairs")
    ax.set_title("Matched Pair Feasibility: Linear vs Quadratic\n(same farm, betas, seed)")
    ax.set_ylim(0, max(counts) * 1.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "matched_pairs.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  matched_pairs.png")


def feasibility_gap_by_size(results):
    """Bar chart: feasibility gap (linear - quadratic) by farm size."""
    sizes = ["small", "medium", "large"]
    lin_feas = []
    quad_feas = []

    for sz in sizes:
        lin = [r for r in results
               if r.get("size_class", r["farm"].split("_")[0]) == sz and r["penalty"] == "linear"]
        quad = [r for r in results
                if r.get("size_class", r["farm"].split("_")[0]) == sz and r["penalty"] == "quadratic"]
        lin_feas.append(sum(1 for r in lin if r["is_feasible"]) / len(lin) * 100 if lin else 0)
        quad_feas.append(sum(1 for r in quad if r["is_feasible"]) / len(quad) * 100 if quad else 0)

    x = np.arange(len(sizes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width / 2, lin_feas, width, label="Linear",
                    color="#2196F3", edgecolor="black", linewidth=0.5)
    bars2 = ax.bar(x + width / 2, quad_feas, width, label="Quadratic",
                    color="#FF9800", edgecolor="black", linewidth=0.5)

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1,
                    f"{h:.1f}%", ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{s.capitalize()}\n({n} wt)" for s, n in
                        zip(sizes, [9, 25, 49])])
    ax.set_ylabel("Feasibility Rate (%)")
    ax.set_title("Feasibility Rate by Farm Size: Linear vs Quadratic")
    ax.set_ylim(0, 100)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "feasibility_by_size.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  feasibility_by_size.png")


def recommended_defaults_table(results):
    """Render the top recommended defaults as a clean table figure."""
    import itertools

    beta1_vals = sorted(set(r["beta1"] for r in results))
    beta2_vals = sorted(set(r["beta2"] for r in results))
    penalties = sorted(set(r["penalty"] for r in results))

    combos = {}
    for pen, b1, b2 in itertools.product(penalties, beta1_vals, beta2_vals):
        subset = [r for r in results
                  if r["penalty"] == pen and r["beta1"] == b1 and r["beta2"] == b2]
        if not subset:
            continue
        feas_rate = sum(1 for r in subset if r["is_feasible"]) / len(subset)
        feas_sub = [r for r in subset if r["is_feasible"]]
        avg_aep = np.mean([r["aep_improvement_pct"] for r in feas_sub]) if feas_sub else 0
        score = feas_rate * avg_aep
        combos[(pen, b1, b2)] = {
            "feas_rate": feas_rate, "avg_aep": avg_aep, "score": score,
        }

    ranked = sorted(combos.items(), key=lambda kv: kv[1]["score"], reverse=True)[:10]

    col_labels = ["Rank", "Penalty", "beta1", "beta2", "Feasibility", "Avg AEP Impr.", "Score"]
    cell_text = []
    for i, ((pen, b1, b2), m) in enumerate(ranked):
        cell_text.append([
            f"{i+1}",
            pen.capitalize(),
            f"{b1:.1f}",
            f"{b2:.3f}",
            f"{m['feas_rate']*100:.0f}%",
            f"{m['avg_aep']:.2f}%",
            f"{m['score']:.2f}",
        ])

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis("off")
    table = ax.table(cellText=cell_text, colLabels=col_labels,
                      loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.5)

    # Style header
    for j in range(len(col_labels)):
        cell = table[0, j]
        cell.set_facecolor("#2196F3")
        cell.set_text_props(color="white", fontweight="bold")

    # Highlight top row
    for j in range(len(col_labels)):
        cell = table[1, j]
        cell.set_facecolor("#E3F2FD")

    ax.set_title("Top 10 Recommended Default Configurations\n"
                  "(Score = Feasibility Rate × Mean AEP Improvement)",
                  fontsize=13, fontweight="bold", pad=20)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "recommended_defaults.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  recommended_defaults.png")


def feasibility_by_beta(results):
    """Feasibility rate by beta1 and beta2, split by penalty."""
    beta1_vals = sorted(set(r["beta1"] for r in results))
    beta2_vals = sorted(set(r["beta2"] for r in results))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # By beta1
    ax = axes[0]
    for pen, color in [("linear", "#2196F3"), ("quadratic", "#FF9800")]:
        rates = []
        for b1 in beta1_vals:
            sub = [r for r in results if r["penalty"] == pen and r["beta1"] == b1]
            rates.append(sum(1 for r in sub if r["is_feasible"]) / len(sub) * 100 if sub else 0)
        ax.plot(beta1_vals, rates, "o-", color=color, label=pen.capitalize(), linewidth=2, markersize=8)
    ax.set_xlabel("beta1 (momentum)")
    ax.set_ylabel("Feasibility Rate (%)")
    ax.set_title("Feasibility vs beta1")
    ax.legend()
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)

    # By beta2
    ax = axes[1]
    for pen, color in [("linear", "#2196F3"), ("quadratic", "#FF9800")]:
        rates = []
        for b2 in beta2_vals:
            sub = [r for r in results if r["penalty"] == pen and r["beta2"] == b2]
            rates.append(sum(1 for r in sub if r["is_feasible"]) / len(sub) * 100 if sub else 0)
        ax.plot(beta2_vals, rates, "o-", color=color, label=pen.capitalize(), linewidth=2, markersize=8)
    ax.set_xlabel("beta2 (RMSprop)")
    ax.set_ylabel("Feasibility Rate (%)")
    ax.set_title("Feasibility vs beta2")
    ax.legend()
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)

    fig.suptitle("Feasibility Sensitivity to Adam Parameters", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "feasibility_vs_beta.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  feasibility_vs_beta.png")


def main():
    os.makedirs(FIGDIR, exist_ok=True)
    results = load_results()
    print(f"Loaded {len(results)} results")
    print("Generating figures:")

    feasibility_heatmaps(results)
    aep_heatmaps(results)
    matched_pair_bar(results)
    feasibility_gap_by_size(results)
    feasibility_by_beta(results)
    recommended_defaults_table(results)

    print(f"\nAll figures saved to {FIGDIR}/")


if __name__ == "__main__":
    main()
