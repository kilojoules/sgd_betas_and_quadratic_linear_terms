"""
Deep dive: Why does linear spacing penalty beat quadratic with Adam SGD?

Investigations:
1. Does quadratic catch up at specific beta combos?
2. Is it a momentum interaction (high beta1 + quadratic = bad)?
3. How do infeasible cases fail - stalling near boundary or oscillating?
4. Feasibility rate gap by farm size/shape
5. Among feasible runs, does quadratic actually give better AEP?
"""

import glob
import json
import os
import sys

import numpy as np


def load_results(results_dir):
    files = sorted(glob.glob(os.path.join(results_dir, "case_*.json")))
    results = []
    for f in files:
        if "_error" in f:
            continue
        with open(f) as fh:
            results.append(json.load(fh))
    return results


def section(title):
    print(f"\n{'=' * 72}")
    print(f"  {title}")
    print(f"{'=' * 72}")


def main():
    results = load_results("results")
    print(f"Loaded {len(results)} results")

    penalties = sorted(set(r["penalty"] for r in results))
    beta1_vals = sorted(set(r["beta1"] for r in results))
    beta2_vals = sorted(set(r["beta2"] for r in results))

    # ---------------------------------------------------------------
    # 1. Where does quadratic actually WIN on feasibility?
    # ---------------------------------------------------------------
    section("1. Feasibility rate: LINEAR - QUADRATIC (positive = linear better)")
    print(f"  {'b1\\b2':>8}" + "".join(f"{b2:>8}" for b2 in beta2_vals))
    for b1 in beta1_vals:
        row = f"  {b1:>8.3f}"
        for b2 in beta2_vals:
            lin = [r for r in results if r["penalty"] == "linear" and r["beta1"] == b1 and r["beta2"] == b2]
            quad = [r for r in results if r["penalty"] == "quadratic" and r["beta1"] == b1 and r["beta2"] == b2]
            if lin and quad:
                f_lin = sum(1 for r in lin if r["is_feasible"]) / len(lin) * 100
                f_quad = sum(1 for r in quad if r["is_feasible"]) / len(quad) * 100
                diff = f_lin - f_quad
                row += f"{diff:>+7.0f}%"
            else:
                row += "       -"
        print(row)

    # ---------------------------------------------------------------
    # 2. Among feasible runs: AEP comparison (quadratic vs linear)
    # ---------------------------------------------------------------
    section("2. AEP improvement (feasible only): QUADRATIC - LINEAR (positive = quadratic better)")
    print(f"  {'b1\\b2':>8}" + "".join(f"{b2:>8}" for b2 in beta2_vals))
    for b1 in beta1_vals:
        row = f"  {b1:>8.3f}"
        for b2 in beta2_vals:
            lin = [r for r in results if r["penalty"] == "linear" and r["beta1"] == b1 and r["beta2"] == b2 and r["is_feasible"]]
            quad = [r for r in results if r["penalty"] == "quadratic" and r["beta1"] == b1 and r["beta2"] == b2 and r["is_feasible"]]
            if lin and quad:
                aep_lin = np.mean([r["aep_improvement_pct"] for r in lin])
                aep_quad = np.mean([r["aep_improvement_pct"] for r in quad])
                diff = aep_quad - aep_lin
                row += f"{diff:>+7.2f}%"
            else:
                row += "       -"
        print(row)

    # ---------------------------------------------------------------
    # 3. Infeasible runs: how bad are the violations?
    # ---------------------------------------------------------------
    section("3. Infeasible runs: mean final constraint violation")

    infeas_lin = [r for r in results if r["penalty"] == "linear" and not r["is_feasible"]]
    infeas_quad = [r for r in results if r["penalty"] == "quadratic" and not r["is_feasible"]]

    if infeas_lin:
        viols_lin = [r["final_constraint_violation"] for r in infeas_lin]
        print(f"  Linear infeasible:   n={len(infeas_lin)}")
        print(f"    median violation:  {np.median(viols_lin):.2e}")
        print(f"    mean violation:    {np.mean(viols_lin):.2e}")
        print(f"    min violation:     {np.min(viols_lin):.2e}")
        print(f"    max violation:     {np.max(viols_lin):.2e}")
        # How many are "close" to feasible?
        close = sum(1 for v in viols_lin if v < 100)
        print(f"    close to feasible (viol < 100): {close}/{len(infeas_lin)} ({close/len(infeas_lin)*100:.0f}%)")
        close10 = sum(1 for v in viols_lin if v < 10)
        print(f"    very close (viol < 10):         {close10}/{len(infeas_lin)} ({close10/len(infeas_lin)*100:.0f}%)")

    if infeas_quad:
        viols_quad = [r["final_constraint_violation"] for r in infeas_quad]
        print(f"\n  Quadratic infeasible: n={len(infeas_quad)}")
        print(f"    median violation:  {np.median(viols_quad):.2e}")
        print(f"    mean violation:    {np.mean(viols_quad):.2e}")
        print(f"    min violation:     {np.min(viols_quad):.2e}")
        print(f"    max violation:     {np.max(viols_quad):.2e}")
        close = sum(1 for v in viols_quad if v < 100)
        print(f"    close to feasible (viol < 100): {close}/{len(infeas_quad)} ({close/len(infeas_quad)*100:.0f}%)")
        close10 = sum(1 for v in viols_quad if v < 10)
        print(f"    very close (viol < 10):         {close10}/{len(infeas_quad)} ({close10/len(infeas_quad)*100:.0f}%)")

    # ---------------------------------------------------------------
    # 4. Interaction: does high beta1 hurt quadratic more?
    # ---------------------------------------------------------------
    section("4. Feasibility rate by beta1 (aggregated over beta2, farms, seeds)")
    print(f"  {'beta1':>8} {'linear':>10} {'quadratic':>10} {'diff':>10}")
    for b1 in beta1_vals:
        lin = [r for r in results if r["penalty"] == "linear" and r["beta1"] == b1]
        quad = [r for r in results if r["penalty"] == "quadratic" and r["beta1"] == b1]
        f_lin = sum(1 for r in lin if r["is_feasible"]) / len(lin) * 100 if lin else 0
        f_quad = sum(1 for r in quad if r["is_feasible"]) / len(quad) * 100 if quad else 0
        print(f"  {b1:>8.1f} {f_lin:>9.1f}% {f_quad:>9.1f}% {f_lin - f_quad:>+9.1f}%")

    section("5. Feasibility rate by beta2 (aggregated over beta1, farms, seeds)")
    print(f"  {'beta2':>8} {'linear':>10} {'quadratic':>10} {'diff':>10}")
    for b2 in beta2_vals:
        lin = [r for r in results if r["penalty"] == "linear" and r["beta2"] == b2]
        quad = [r for r in results if r["penalty"] == "quadratic" and r["beta2"] == b2]
        f_lin = sum(1 for r in lin if r["is_feasible"]) / len(lin) * 100 if lin else 0
        f_quad = sum(1 for r in quad if r["is_feasible"]) / len(quad) * 100 if quad else 0
        print(f"  {b2:>8.3f} {f_lin:>9.1f}% {f_quad:>9.1f}% {f_lin - f_quad:>+9.1f}%")

    # ---------------------------------------------------------------
    # 6. Iteration to feasible: does quadratic take longer?
    # ---------------------------------------------------------------
    section("6. Iterations to reach feasibility (feasible runs only)")
    print(f"  {'b1\\b2':>8}" + "".join(f"{'L':>4}{b2:<4}" for b2 in beta2_vals))
    print(f"  {'':>8}" + "".join(f"{'Q':>4}{b2:<4}" for b2 in beta2_vals))
    print()
    for b1 in beta1_vals:
        row_lin = f"  {b1:>7.1f}L"
        row_quad = f"  {'':>7} Q"
        for b2 in beta2_vals:
            lin = [r for r in results if r["penalty"] == "linear" and r["beta1"] == b1 and r["beta2"] == b2 and r["is_feasible"] and r["iter_to_feasible"] >= 0]
            quad = [r for r in results if r["penalty"] == "quadratic" and r["beta1"] == b1 and r["beta2"] == b2 and r["is_feasible"] and r["iter_to_feasible"] >= 0]
            if lin:
                row_lin += f"{np.mean([r['iter_to_feasible'] for r in lin]):>8.0f}"
            else:
                row_lin += "       -"
            if quad:
                row_quad += f"{np.mean([r['iter_to_feasible'] for r in quad]):>8.0f}"
            else:
                row_quad += "       -"
        print(row_lin)
        print(row_quad)
        print()

    # ---------------------------------------------------------------
    # 7. Farm-size breakdown: where is the gap biggest?
    # ---------------------------------------------------------------
    section("7. Feasibility gap (linear - quadratic) by farm size")
    sizes = sorted(set(r.get("size_class", r["farm"].split("_")[0]) for r in results))
    print(f"  {'size':<12} {'lin_feas%':>10} {'quad_feas%':>11} {'gap':>8} {'lin_AEP':>9} {'quad_AEP':>10}")
    for sz in sizes:
        lin = [r for r in results if r.get("size_class", r["farm"].split("_")[0]) == sz and r["penalty"] == "linear"]
        quad = [r for r in results if r.get("size_class", r["farm"].split("_")[0]) == sz and r["penalty"] == "quadratic"]
        f_lin = sum(1 for r in lin if r["is_feasible"]) / len(lin) * 100 if lin else 0
        f_quad = sum(1 for r in quad if r["is_feasible"]) / len(quad) * 100 if quad else 0
        aep_lin = np.mean([r["aep_improvement_pct"] for r in lin if r["is_feasible"]]) if any(r["is_feasible"] for r in lin) else 0
        aep_quad = np.mean([r["aep_improvement_pct"] for r in quad if r["is_feasible"]]) if any(r["is_feasible"] for r in quad) else 0
        print(f"  {sz:<12} {f_lin:>9.1f}% {f_quad:>10.1f}% {f_lin-f_quad:>+7.1f}% {aep_lin:>8.2f}% {aep_quad:>9.2f}%")

    # ---------------------------------------------------------------
    # 8. The "safe zone": beta combos where BOTH achieve 100% feasibility
    # ---------------------------------------------------------------
    section("8. Beta combos where BOTH penalties reach 100% feasibility")
    print(f"  {'beta1':>6} {'beta2':>6} {'AEP_lin':>9} {'AEP_quad':>10} {'quad-lin':>10}")
    both_feasible = []
    for b1 in beta1_vals:
        for b2 in beta2_vals:
            lin = [r for r in results if r["penalty"] == "linear" and r["beta1"] == b1 and r["beta2"] == b2]
            quad = [r for r in results if r["penalty"] == "quadratic" and r["beta1"] == b1 and r["beta2"] == b2]
            if not lin or not quad:
                continue
            f_lin = sum(1 for r in lin if r["is_feasible"]) / len(lin) * 100
            f_quad = sum(1 for r in quad if r["is_feasible"]) / len(quad) * 100
            if f_lin == 100 and f_quad == 100:
                aep_lin = np.mean([r["aep_improvement_pct"] for r in lin if r["is_feasible"]])
                aep_quad = np.mean([r["aep_improvement_pct"] for r in quad if r["is_feasible"]])
                print(f"  {b1:>6.1f} {b2:>6.3f} {aep_lin:>8.2f}% {aep_quad:>9.2f}% {aep_quad-aep_lin:>+9.2f}%")
                both_feasible.append((b1, b2, aep_lin, aep_quad))

    if both_feasible:
        avg_diff = np.mean([q - l for _, _, l, q in both_feasible])
        print(f"\n  Average AEP difference (quad - lin) in safe zone: {avg_diff:+.3f}%")

    # ---------------------------------------------------------------
    # 9. Per-farm matched comparison: same seed, same betas
    # ---------------------------------------------------------------
    section("9. Matched pair analysis: same (farm, beta1, beta2, seed)")

    # Build lookup
    from collections import defaultdict
    lookup = defaultdict(dict)
    for r in results:
        key = (r["farm"], r["beta1"], r["beta2"], r["seed"])
        lookup[key][r["penalty"]] = r

    n_pairs = 0
    lin_wins_feas = 0
    quad_wins_feas = 0
    ties_feas = 0
    quad_better_aep_when_both_feas = 0
    lin_better_aep_when_both_feas = 0
    both_feas_count = 0

    for key, pens in lookup.items():
        if "linear" not in pens or "quadratic" not in pens:
            continue
        n_pairs += 1
        l = pens["linear"]
        q = pens["quadratic"]
        if l["is_feasible"] and not q["is_feasible"]:
            lin_wins_feas += 1
        elif q["is_feasible"] and not l["is_feasible"]:
            quad_wins_feas += 1
        elif l["is_feasible"] and q["is_feasible"]:
            ties_feas += 1
            both_feas_count += 1
            if q["aep_improvement_pct"] > l["aep_improvement_pct"]:
                quad_better_aep_when_both_feas += 1
            else:
                lin_better_aep_when_both_feas += 1
        else:
            ties_feas += 1  # both infeasible

    print(f"  Total matched pairs: {n_pairs}")
    print(f"  Linear feasible, quadratic not: {lin_wins_feas} ({lin_wins_feas/n_pairs*100:.1f}%)")
    print(f"  Quadratic feasible, linear not: {quad_wins_feas} ({quad_wins_feas/n_pairs*100:.1f}%)")
    print(f"  Both same feasibility: {ties_feas} ({ties_feas/n_pairs*100:.1f}%)")
    print(f"\n  When BOTH feasible ({both_feas_count} pairs):")
    print(f"    Quadratic gives better AEP: {quad_better_aep_when_both_feas} ({quad_better_aep_when_both_feas/both_feas_count*100:.1f}%)")
    print(f"    Linear gives better AEP:    {lin_better_aep_when_both_feas} ({lin_better_aep_when_both_feas/both_feas_count*100:.1f}%)")

    # Mean AEP diff in matched feasible pairs
    diffs = []
    for key, pens in lookup.items():
        if "linear" not in pens or "quadratic" not in pens:
            continue
        l = pens["linear"]
        q = pens["quadratic"]
        if l["is_feasible"] and q["is_feasible"]:
            diffs.append(q["aep_improvement_pct"] - l["aep_improvement_pct"])
    if diffs:
        print(f"    Mean AEP diff (quad - lin): {np.mean(diffs):+.4f}%")
        print(f"    Median AEP diff:            {np.median(diffs):+.4f}%")


if __name__ == "__main__":
    main()
