"""
Analyze results from the TopFarm SGD parameter study.

Usage:
    python analyze_results.py [--results-dir results]
"""

import argparse
import glob
import itertools
import json
import os
import sys

import numpy as np


def load_results(results_dir):
    """Load all case JSON files into a list of dicts."""
    files = sorted(glob.glob(os.path.join(results_dir, "case_*.json")))
    results = []
    errors = 0
    for f in files:
        if "_error" in f:
            errors += 1
            continue
        with open(f) as fh:
            results.append(json.load(fh))
    return results, errors


def print_section(title):
    print(f"\n{'=' * 72}")
    print(f"  {title}")
    print(f"{'=' * 72}")


def summarize_subset(subset):
    """Compute summary statistics for a list of result dicts."""
    n = len(subset)
    if n == 0:
        return None
    feas = sum(1 for r in subset if r["is_feasible"]) / n * 100
    avg_viol = np.mean([r["final_constraint_violation"] for r in subset])
    avg_aep = np.mean([r["aep_improvement_pct"] for r in subset])
    feas_iters = [r["iter_to_feasible"] for r in subset if r["iter_to_feasible"] >= 0]
    avg_feas_iter = np.mean(feas_iters) if feas_iters else float("nan")
    avg_time = np.mean([r["wall_time_s"] for r in subset])
    return {
        "n": n, "feas_pct": feas, "avg_viol": avg_viol,
        "avg_aep": avg_aep, "avg_feas_iter": avg_feas_iter, "avg_time": avg_time,
    }


def analyze(results):
    farms = sorted(set(r["farm"] for r in results))
    penalties = sorted(set(r["penalty"] for r in results))
    beta1_vals = sorted(set(r["beta1"] for r in results))
    beta2_vals = sorted(set(r["beta2"] for r in results))
    size_classes = sorted(set(r.get("size_class", r["farm"].split("_")[0]) for r in results))
    shapes = sorted(set(r.get("shape", "unknown") for r in results))

    # ------------------------------------------------------------------
    # 1. Linear vs Quadratic spacing penalty by farm
    # ------------------------------------------------------------------
    print_section("LINEAR vs QUADRATIC Spacing Penalty (by farm config)")

    for farm in farms:
        print(f"\n--- {farm} ---")
        print(f"  {'Penalty':<12} {'Feas%':>7} {'Avg Viol':>12} "
              f"{'AEP Impr%':>10} {'Iter->Feas':>11} {'Time(s)':>9}")
        for pen in penalties:
            subset = [r for r in results if r["farm"] == farm and r["penalty"] == pen]
            s = summarize_subset(subset)
            if s:
                print(f"  {pen:<12} {s['feas_pct']:>6.1f}% {s['avg_viol']:>12.4f} "
                      f"{s['avg_aep']:>10.2f} {s['avg_feas_iter']:>11.1f} {s['avg_time']:>9.1f}")

    # ------------------------------------------------------------------
    # 2. Effect of farm shape (aggregated across sizes)
    # ------------------------------------------------------------------
    print_section("Effect of Farm SHAPE (aggregated across all beta/penalty/seed)")

    print(f"  {'Shape':<12} {'Feas%':>7} {'Avg Viol':>12} "
          f"{'AEP Impr%':>10} {'Iter->Feas':>11} {'Time(s)':>9}")
    for sh in shapes:
        subset = [r for r in results if r.get("shape", "unknown") == sh]
        s = summarize_subset(subset)
        if s:
            print(f"  {sh:<12} {s['feas_pct']:>6.1f}% {s['avg_viol']:>12.4f} "
                  f"{s['avg_aep']:>10.2f} {s['avg_feas_iter']:>11.1f} {s['avg_time']:>9.1f}")

    # ------------------------------------------------------------------
    # 3. Effect of farm size (aggregated across shapes)
    # ------------------------------------------------------------------
    print_section("Effect of Farm SIZE (aggregated across all beta/penalty/seed)")

    print(f"  {'Size':<12} {'Feas%':>7} {'Avg Viol':>12} "
          f"{'AEP Impr%':>10} {'Iter->Feas':>11} {'Time(s)':>9}")
    for sz in size_classes:
        subset = [r for r in results if r.get("size_class", r["farm"].split("_")[0]) == sz]
        s = summarize_subset(subset)
        if s:
            print(f"  {sz:<12} {s['feas_pct']:>6.1f}% {s['avg_viol']:>12.4f} "
                  f"{s['avg_aep']:>10.2f} {s['avg_feas_iter']:>11.1f} {s['avg_time']:>9.1f}")

    # ------------------------------------------------------------------
    # 4. Best penalty mode per shape x size
    # ------------------------------------------------------------------
    print_section("Best PENALTY mode per farm shape x size")

    for sz in size_classes:
        for sh in shapes:
            subset_farm = [r for r in results
                           if r.get("size_class", r["farm"].split("_")[0]) == sz
                           and r.get("shape", "unknown") == sh]
            if not subset_farm:
                continue
            print(f"\n  {sz} / {sh}:")
            for pen in penalties:
                subset = [r for r in subset_farm if r["penalty"] == pen]
                s = summarize_subset(subset)
                if s:
                    print(f"    {pen:<12} feas={s['feas_pct']:.0f}%  AEP={s['avg_aep']:.2f}%  "
                          f"viol={s['avg_viol']:.4f}  time={s['avg_time']:.1f}s")

    # ------------------------------------------------------------------
    # 5. Beta1 x Beta2 heatmaps
    # ------------------------------------------------------------------
    print_section("BETA1 x BETA2 Feasibility Rate % (aggregated across all farms/seeds)")

    for pen in penalties:
        print(f"\n--- penalty={pen} ---")
        header = f"  {'b1\\b2':>8}" + "".join(f"{b2:>8}" for b2 in beta2_vals)
        print(header)
        for b1 in beta1_vals:
            row = f"  {b1:>8.3f}"
            for b2 in beta2_vals:
                subset = [r for r in results
                          if r["penalty"] == pen and r["beta1"] == b1 and r["beta2"] == b2]
                if subset:
                    feas = sum(1 for r in subset if r["is_feasible"]) / len(subset) * 100
                    row += f"{feas:>7.0f}%"
                else:
                    row += "       -"
            print(row)

    print_section("BETA1 x BETA2 Mean AEP Improvement % (feasible runs only)")

    for pen in penalties:
        print(f"\n--- penalty={pen} ---")
        header = f"  {'b1\\b2':>8}" + "".join(f"{b2:>8}" for b2 in beta2_vals)
        print(header)
        for b1 in beta1_vals:
            row = f"  {b1:>8.3f}"
            for b2 in beta2_vals:
                subset = [r for r in results
                          if r["penalty"] == pen and r["beta1"] == b1 and r["beta2"] == b2
                          and r["is_feasible"]]
                if subset:
                    avg = np.mean([r["aep_improvement_pct"] for r in subset])
                    row += f"{avg:>7.2f}%"
                else:
                    row += "       -"
            print(row)

    # ------------------------------------------------------------------
    # 6. Beta sensitivity by farm size/shape
    # ------------------------------------------------------------------
    print_section("Do optimal beta values depend on farm size?")

    for sz in size_classes:
        print(f"\n--- {sz} farms ---")
        best_score = -np.inf
        best_combo = None
        for pen, b1, b2 in itertools.product(penalties, beta1_vals, beta2_vals):
            subset = [r for r in results
                      if r.get("size_class", r["farm"].split("_")[0]) == sz
                      and r["penalty"] == pen and r["beta1"] == b1 and r["beta2"] == b2]
            if not subset:
                continue
            feas_rate = sum(1 for r in subset if r["is_feasible"]) / len(subset)
            feas_sub = [r for r in subset if r["is_feasible"]]
            avg_aep = np.mean([r["aep_improvement_pct"] for r in feas_sub]) if feas_sub else 0
            score = feas_rate * avg_aep
            if score > best_score:
                best_score = score
                best_combo = (pen, b1, b2, feas_rate, avg_aep)
        if best_combo:
            pen, b1, b2, fr, aep = best_combo
            print(f"  Best: penalty={pen}, beta1={b1}, beta2={b2}  "
                  f"(feas={fr*100:.0f}%, AEP={aep:.2f}%, score={best_score:.3f})")

    print_section("Do optimal beta values depend on farm shape?")

    for sh in shapes:
        print(f"\n--- {sh} farms ---")
        best_score = -np.inf
        best_combo = None
        for pen, b1, b2 in itertools.product(penalties, beta1_vals, beta2_vals):
            subset = [r for r in results
                      if r.get("shape", "unknown") == sh
                      and r["penalty"] == pen and r["beta1"] == b1 and r["beta2"] == b2]
            if not subset:
                continue
            feas_rate = sum(1 for r in subset if r["is_feasible"]) / len(subset)
            feas_sub = [r for r in subset if r["is_feasible"]]
            avg_aep = np.mean([r["aep_improvement_pct"] for r in feas_sub]) if feas_sub else 0
            score = feas_rate * avg_aep
            if score > best_score:
                best_score = score
                best_combo = (pen, b1, b2, feas_rate, avg_aep)
        if best_combo:
            pen, b1, b2, fr, aep = best_combo
            print(f"  Best: penalty={pen}, beta1={b1}, beta2={b2}  "
                  f"(feas={fr*100:.0f}%, AEP={aep:.2f}%, score={best_score:.3f})")

    # ------------------------------------------------------------------
    # 7. Top 10 overall
    # ------------------------------------------------------------------
    print_section("TOP 10 Configurations (by AEP improvement, feasible only)")

    feasible = [r for r in results if r["is_feasible"]]
    if not feasible:
        print("  No feasible solutions found!")
        return

    ranked = sorted(feasible, key=lambda r: r["aep_improvement_pct"], reverse=True)
    print(f"  {'#':>3} {'Farm':<22} {'Pen':<10} {'B1':>5} {'B2':>6} "
          f"{'Sd':>3} {'AEP%':>8} {'Viol':>10} {'Time':>7}")
    for i, r in enumerate(ranked[:10]):
        print(f"  {i+1:>3} {r['farm']:<22} {r['penalty']:<10} {r['beta1']:>5.2f} {r['beta2']:>6.3f} "
              f"{r['seed']:>3} {r['aep_improvement_pct']:>7.2f}% "
              f"{r['final_constraint_violation']:>10.4f} {r['wall_time_s']:>7.1f}")

    # ------------------------------------------------------------------
    # 8. Recommended defaults
    # ------------------------------------------------------------------
    print_section("RECOMMENDED DEFAULTS (score = feasibility_rate * mean_AEP_improvement)")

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
            "feas_rate": feas_rate, "avg_aep": avg_aep, "score": score, "n": len(subset),
        }

    ranked_combos = sorted(combos.items(), key=lambda kv: kv[1]["score"], reverse=True)
    print(f"\n  {'#':>3} {'Penalty':<10} {'Beta1':>6} {'Beta2':>6} "
          f"{'Feas%':>6} {'AvgAEP%':>8} {'Score':>8}")
    for i, ((pen, b1, b2), m) in enumerate(ranked_combos[:15]):
        print(f"  {i+1:>3} {pen:<10} {b1:>6.2f} {b2:>6.3f} "
              f"{m['feas_rate']*100:>5.0f}% {m['avg_aep']:>7.2f}% {m['score']:>8.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    results, errors = load_results(args.results_dir)
    print(f"Loaded {len(results)} results, {errors} errors")

    if not results:
        print("No results found. Run the parameter study first.")
        sys.exit(1)

    analyze(results)


if __name__ == "__main__":
    main()
