"""
Parameter study for TopFarm2 SGD driver:
  1) Linear vs quadratic spacing constraint penalty
  2) Beta1 / Beta2 sweep for the Adam optimizer
  3) Wind farm shape & size effects

Based on the advanced examples in docs/notebooks/sgd_slsqp_comparison.ipynb
and topfarm/tests/test_drivers/test_sgd.py.

Usage:
  # Run all cases with up to 10 parallel workers:
  python run_parameter_study.py --max-parallel 10

  # Single case (for debugging):
  python run_parameter_study.py --case-id 0

  # Generate the full case matrix (dry-run, prints to stdout):
  python run_parameter_study.py --list-cases

  # Run benchmark to estimate total wall time:
  python run_parameter_study.py --benchmark
"""

import argparse
import itertools
import json
import os
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Case matrix
# ---------------------------------------------------------------------------

# Farm configurations: vary both size (n_wt) and shape (boundary geometry).
# Boundary shapes:
#   square    - equal sides
#   elongated - 3:1 aspect ratio (long corridor-like site)
#   irregular - convex pentagon (realistic coastal site shape)
FARMS = {
    # ---- small farms (9 wt) ----
    "small_square": {
        "n_wt": 9, "shape": "square",
        "spacing_D": 3, "maxiter": 400,
    },
    "small_elongated": {
        "n_wt": 9, "shape": "elongated",
        "spacing_D": 3, "maxiter": 400,
    },
    # ---- medium farms (25 wt) ----
    "medium_square": {
        "n_wt": 25, "shape": "square",
        "spacing_D": 5, "maxiter": 1000,
    },
    "medium_elongated": {
        "n_wt": 25, "shape": "elongated",
        "spacing_D": 5, "maxiter": 1000,
    },
    "medium_irregular": {
        "n_wt": 25, "shape": "irregular",
        "spacing_D": 5, "maxiter": 1000,
    },
    # ---- large farms (49 wt) ----
    "large_square": {
        "n_wt": 49, "shape": "square",
        "spacing_D": 5, "maxiter": 2000,
    },
    "large_irregular": {
        "n_wt": 49, "shape": "irregular",
        "spacing_D": 5, "maxiter": 2000,
    },
    # ---- xlarge farms (100 wt) ----
    "xlarge_square": {
        "n_wt": 100, "shape": "square",
        "spacing_D": 5, "maxiter": 3000,
    },
    "xlarge_irregular": {
        "n_wt": 100, "shape": "irregular",
        "spacing_D": 5, "maxiter": 3000,
    },
    # ---- xxlarge farms (225 wt) ----
    "xxlarge_square": {
        "n_wt": 225, "shape": "square",
        "spacing_D": 5, "maxiter": 5000,
    },
    "xxlarge_irregular": {
        "n_wt": 225, "shape": "irregular",
        "spacing_D": 5, "maxiter": 5000,
    },
}

PENALTY_MODES = ["linear", "quadratic"]

BETA_GRID = {
    "beta1": [0.0, 0.1, 0.3, 0.5, 0.7, 0.9],
    "beta2": [0.0, 0.1, 0.2, 0.5, 0.8, 0.999],
}

SEEDS = [0, 1, 2]  # repeat each config 3x for robustness


def build_case_matrix():
    """Return a list of dicts, one per case."""
    cases = []
    for farm_name, beta1, beta2, penalty, seed in itertools.product(
        FARMS, BETA_GRID["beta1"], BETA_GRID["beta2"], PENALTY_MODES, SEEDS
    ):
        cases.append({
            "farm": farm_name,
            "beta1": beta1,
            "beta2": beta2,
            "penalty": penalty,
            "seed": seed,
        })
    return cases


# ---------------------------------------------------------------------------
# Boundary generation
# ---------------------------------------------------------------------------

def make_boundary_and_positions(farm_cfg, D, seed):
    """Return (boundary_array, boundary_type, x0, y0) for a farm config."""
    n_wt = farm_cfg["n_wt"]
    spacing_D = farm_cfg["spacing_D"]
    shape = farm_cfg["shape"]
    np.random.seed(seed)

    # Total area sized so turbines can fit at spacing_D apart
    area = n_wt * (spacing_D * D) ** 2

    if shape == "square":
        side = np.sqrt(area)
        boundary = np.array([(0, 0), (side, 0), (side, side), (0, side)])
        btype = "rectangle"
        x0 = np.random.uniform(0, side, n_wt)
        y0 = np.random.uniform(0, side, n_wt)

    elif shape == "elongated":
        # 3:1 aspect ratio
        h = np.sqrt(area / 3)
        w = 3 * h
        boundary = np.array([(0, 0), (w, 0), (w, h), (0, h)])
        btype = "rectangle"
        x0 = np.random.uniform(0, w, n_wt)
        y0 = np.random.uniform(0, h, n_wt)

    elif shape == "irregular":
        # Convex pentagon — roughly fits same area
        r = np.sqrt(area / (2.5 * np.sin(2 * np.pi / 5)))  # radius of enclosing regular pentagon
        angles = np.linspace(0, 2 * np.pi, 6)[:-1] + np.pi / 2
        # Perturb radii slightly for asymmetry
        radii = r * np.array([1.0, 0.85, 1.1, 0.95, 1.05])
        boundary = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
        # Shift so min is at origin
        boundary[:, 0] -= boundary[:, 0].min()
        boundary[:, 1] -= boundary[:, 1].min()
        btype = "polygon"
        # Random points inside polygon via rejection sampling
        from shapely.geometry import Polygon, Point
        poly = Polygon(boundary)
        xmin, ymin, xmax, ymax = poly.bounds
        pts = []
        while len(pts) < n_wt:
            px = np.random.uniform(xmin, xmax)
            py = np.random.uniform(ymin, ymax)
            if poly.contains(Point(px, py)):
                pts.append((px, py))
        pts = np.array(pts)
        x0, y0 = pts[:, 0], pts[:, 1]
    else:
        raise ValueError(f"Unknown shape: {shape}")

    return boundary, btype, x0, y0


# ---------------------------------------------------------------------------
# Constraint aggregation with selectable penalty
# ---------------------------------------------------------------------------

def make_constraint_aggregation(constraint_comp, n_wt, min_spacing_m, windTurbines, penalty_mode):
    """Build a ConstraintAggregation with linear or quadratic spacing penalty."""
    from topfarm.constraint_components.constraint_aggregation import ConstraintAggregation
    from topfarm.constraint_components.spacing import SpacingConstraint
    from topfarm.constraint_components.boundary import XYBoundaryConstraint, MultiWFBoundaryConstraint

    constraints = [SpacingConstraint(min_spacing_m), constraint_comp]

    if penalty_mode == "linear":
        def constr_aggr_func(wtSeparationSquared, boundaryDistances, **kwargs):
            sep = wtSeparationSquared - min_spacing_m ** 2
            sep = sep[sep < 0]
            bd = boundaryDistances[boundaryDistances < 0]
            return np.sum(-1 * sep) + np.sum(bd ** 2)

        def constr_aggr_grad(wtSeparationSquared, boundaryDistances, **kwargs):
            sep = wtSeparationSquared - min_spacing_m ** 2
            J_sep = np.zeros_like(wtSeparationSquared)
            J_sep[np.where(sep < 0)] = -1
            J_bd = np.zeros_like(boundaryDistances)
            J_bd[np.where(boundaryDistances < 0)] = 2 * boundaryDistances[np.where(boundaryDistances < 0)]
            return [[J_sep], [J_bd]]

    elif penalty_mode == "quadratic":
        def constr_aggr_func(wtSeparationSquared, boundaryDistances, **kwargs):
            sep = wtSeparationSquared - min_spacing_m ** 2
            sep = sep[sep < 0]
            bd = boundaryDistances[boundaryDistances < 0]
            return np.sum(sep ** 2) + np.sum(bd ** 2)

        def constr_aggr_grad(wtSeparationSquared, boundaryDistances, **kwargs):
            sep = wtSeparationSquared - min_spacing_m ** 2
            J_sep = np.zeros_like(wtSeparationSquared)
            J_sep[np.where(sep < 0)] = 2 * sep[np.where(sep < 0)]
            J_bd = np.zeros_like(boundaryDistances)
            J_bd[np.where(boundaryDistances < 0)] = 2 * boundaryDistances[np.where(boundaryDistances < 0)]
            return [[J_sep], [J_bd]]
    else:
        raise ValueError(f"Unknown penalty mode: {penalty_mode}")

    # Build input key shapes
    input_keys = []
    for cons in constraints:
        if isinstance(cons, (XYBoundaryConstraint, MultiWFBoundaryConstraint)):
            comp = cons.get_comp(n_wt)
            zeros = comp.zeros
            input_keys.append(("boundaryDistances", zeros))
        elif isinstance(cons, SpacingConstraint):
            zeros = np.zeros(int(n_wt * (n_wt - 1) / 2))
            input_keys.append(("wtSeparationSquared", zeros))

    name = "sgd_constraint"
    component_args = {
        "input_keys": input_keys,
        "n_wt": n_wt,
        "cost_function": constr_aggr_func,
        "cost_gradient_function": constr_aggr_grad,
        "objective": False,
        "output_keys": [(name, 0)],
        "use_constraint_violation": False,
    }
    constraint_args = {"name": name, "lower": 0}

    return ConstraintAggregation(
        constraints, component_args=component_args, constraint_args=constraint_args
    )


# ---------------------------------------------------------------------------
# Run a single case
# ---------------------------------------------------------------------------

def run_case(case):
    """Execute one parameter combination, return a results dict."""
    from py_wake.deficit_models.gaussian import BastankhahGaussian
    from py_wake.examples.data.lillgrund import LillgrundSite
    from py_wake.utils.gradients import autograd
    from py_wake.examples.data.hornsrev1 import HornsrevV80

    from topfarm.cost_models.cost_model_wrappers import CostModelComponent
    from topfarm.easy_drivers import EasySGDDriver
    from topfarm.constraint_components.boundary import XYBoundaryConstraint
    from topfarm import TopFarmProblem

    farm_cfg = FARMS[case["farm"]]
    maxiter = farm_cfg["maxiter"]

    # Site & turbine
    site = LillgrundSite()
    site.interp_method = "linear"
    wt = HornsrevV80()
    wake_model = BastankhahGaussian(site, wt)
    D = wt.diameter()

    # Layout and boundary
    boundary, btype, x0, y0 = make_boundary_and_positions(farm_cfg, D, case["seed"])
    n_wt = farm_cfg["n_wt"]

    # Wind resource sampling
    dirs = np.arange(0, 360, 1)
    ws_range = np.arange(3, 25, 1)
    lw = site.local_wind(x0, y0, wd=dirs, ws=ws_range)
    freqs = lw.Sector_frequency_ilk[0, :, 0]
    As = lw.Weibull_A_ilk[0, :, 0]
    ks = lw.Weibull_k_ilk[0, :, 0]
    samps = 50

    # Stochastic AEP objective (value unused by SGD; only gradient matters)
    def aep_func(x, y, **kwargs):
        return 0

    def aep_jac(x, y, **kwargs):
        idx = np.random.choice(np.arange(dirs.size), samps, p=freqs)
        wd = dirs[idx]
        A = As[idx]
        k = ks[idx]
        ws = A * np.random.weibull(k)
        jx, jy = wake_model.aep_gradients(
            gradient_method=autograd, wrt_arg=["x", "y"],
            x=x, y=y, ws=ws, wd=wd, time=True,
        )
        return np.array([np.atleast_2d(jx), np.atleast_2d(jy)]) * 1e6

    # Deterministic AEP for final evaluation
    def aep_full(x, y):
        wd = np.arange(0, 360, 1)
        ws = np.arange(3, 25, 1)
        return float(wake_model(x, y, wd=wd, ws=ws).aep().sum().values * 1e6)

    aep_comp = CostModelComponent(
        input_keys=["x", "y"], n_wt=n_wt,
        cost_function=aep_func, objective=True,
        cost_gradient_function=aep_jac, maximize=True,
    )

    # Constraints
    min_spacing_m = 2 * D
    constraint_comp = XYBoundaryConstraint(boundary, btype)
    agg_constraint = make_constraint_aggregation(
        constraint_comp, n_wt, min_spacing_m, wt, case["penalty"],
    )

    # Driver
    driver = EasySGDDriver(
        maxiter=maxiter,
        learning_rate=D / 5,
        beta1=case["beta1"],
        beta2=case["beta2"],
        gamma_min_factor=0.1,
        speedupSGD=True,
        sgd_thresh=0.1,
    )

    # Problem
    tf = TopFarmProblem(
        design_vars={"x": x0, "y": y0},
        cost_comp=aep_comp,
        constraints=agg_constraint,
        driver=driver,
        plot_comp=None,
        expected_cost=1,
    )

    # Run
    tic = time.time()
    cost, state, recorder = tf.optimize()
    wall_time = time.time() - tic

    # Collect metrics
    constr_history = recorder["sgd_constraint"]
    final_violation = float(constr_history[-1])

    # Iteration at which constraints first satisfied (< 1 m^2)
    satisfied_mask = np.array(constr_history) < 1.0
    iter_to_feasible = int(np.argmax(satisfied_mask)) if satisfied_mask.any() else -1

    # Final AEP evaluation
    xf, yf = state["x"], state["y"]
    aep_final = aep_full(xf, yf)
    aep_initial = aep_full(x0, y0)

    # Extract farm shape metadata
    size_class = case["farm"].split("_")[0]  # small / medium / large

    return {
        **case,
        "size_class": size_class,
        "shape": farm_cfg["shape"],
        "n_wt": n_wt,
        "maxiter": maxiter,
        "wall_time_s": wall_time,
        "final_constraint_violation": final_violation,
        "iter_to_feasible": iter_to_feasible,
        "is_feasible": final_violation < 1.0,
        "aep_initial": aep_initial,
        "aep_final": aep_final,
        "aep_improvement_pct": (aep_final - aep_initial) / abs(aep_initial) * 100,
        "n_iterations": len(constr_history),
    }


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def run_benchmark():
    """Run a few representative cases and estimate total study wall time."""
    cases = build_case_matrix()

    # Pick one case per farm to benchmark
    bench_cases = {}
    for c in cases:
        if c["farm"] not in bench_cases and c["beta1"] == 0.1 and c["beta2"] == 0.2 and c["seed"] == 0 and c["penalty"] == "linear":
            bench_cases[c["farm"]] = c

    print("Benchmarking one case per farm configuration...")
    print(f"Total cases in full study: {len(cases)}")
    print()

    farm_times = {}
    for farm_name, case in sorted(bench_cases.items()):
        print(f"  Running {farm_name} (n_wt={FARMS[farm_name]['n_wt']}, "
              f"maxiter={FARMS[farm_name]['maxiter']})...", end=" ", flush=True)
        tic = time.time()
        try:
            result = run_case(case)
            elapsed = time.time() - tic
            farm_times[farm_name] = elapsed
            print(f"{elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - tic
            farm_times[farm_name] = elapsed
            print(f"FAILED after {elapsed:.1f}s: {e}")

    # Count how many cases use each farm
    farm_counts = {}
    for c in cases:
        farm_counts[c["farm"]] = farm_counts.get(c["farm"], 0) + 1

    print("\n--- Time estimate ---")
    total_core_seconds = 0
    for farm_name in sorted(farm_times):
        n = farm_counts[farm_name]
        t = farm_times[farm_name]
        subtotal = n * t
        total_core_seconds += subtotal
        print(f"  {farm_name:<25} {n:>4} cases x {t:>7.1f}s = {subtotal/3600:>7.1f} core-hours")

    total_core_hours = total_core_seconds / 3600
    max_parallel = 10
    wall_hours = total_core_hours / max_parallel

    print(f"\n  Total core-time:  {total_core_hours:.1f} core-hours")
    print(f"  At {max_parallel} parallel jobs: ~{wall_hours:.1f} wall-hours ({wall_hours/24:.1f} days)")
    print(f"\n  Total cases: {len(cases)}")


# ---------------------------------------------------------------------------
# Worker for parallel execution
# ---------------------------------------------------------------------------

def _run_one(args_tuple):
    """Run a single case in a worker process. Returns (case_id, result_or_error)."""
    cid, case, outdir = args_tuple
    warnings.filterwarnings("ignore")
    try:
        result = run_case(case)
        result["case_id"] = cid
        outfile = os.path.join(outdir, f"case_{cid:04d}.json")
        with open(outfile, "w") as f:
            json.dump(result, f, indent=2, default=str)
        return cid, result
    except Exception as e:
        errfile = os.path.join(outdir, f"case_{cid:04d}_error.json")
        with open(errfile, "w") as f:
            json.dump({"case_id": cid, **case, "error": str(e),
                        "traceback": traceback.format_exc()}, f, indent=2)
        return cid, {"error": str(e)}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="TopFarm SGD parameter study")
    parser.add_argument("--max-parallel", type=int, default=1,
                        help="Max parallel workers (default: 1 = sequential)")
    parser.add_argument("--case-id", type=int, nargs="+",
                        help="Run only these case index(es)")
    parser.add_argument("--list-cases", action="store_true",
                        help="Print the full case matrix and exit")
    parser.add_argument("--benchmark", action="store_true",
                        help="Run a few cases to estimate total wall time")
    parser.add_argument("--outdir", default="results",
                        help="Directory for result JSON files")
    args = parser.parse_args()

    cases = build_case_matrix()

    if args.list_cases:
        print(f"Total cases: {len(cases)}")
        for i, c in enumerate(cases):
            print(f"  {i:4d}  {c}")
        return

    if args.benchmark:
        run_benchmark()
        return

    # Determine which cases to run
    if args.case_id is not None:
        case_ids = args.case_id
    else:
        case_ids = list(range(len(cases)))

    # Skip already-completed cases
    os.makedirs(args.outdir, exist_ok=True)
    todo = []
    for cid in case_ids:
        outfile = os.path.join(args.outdir, f"case_{cid:04d}.json")
        if os.path.exists(outfile):
            continue
        todo.append(cid)

    skipped = len(case_ids) - len(todo)
    if skipped > 0:
        print(f"Skipping {skipped} already-completed cases")
    print(f"Running {len(todo)} cases with max {args.max_parallel} parallel workers")

    if not todo:
        print("All cases already completed.")
        return

    t0 = time.time()
    completed = 0
    failed = 0

    if args.max_parallel <= 1:
        # Sequential
        for cid in todo:
            case = cases[cid]
            print(f"[{completed+failed+1}/{len(todo)}] Case {cid}: {case}")
            _, result = _run_one((cid, case, args.outdir))
            if "error" in result:
                failed += 1
                print(f"  FAILED: {result['error']}")
            else:
                completed += 1
                print(f"  feasible={result['is_feasible']}, "
                      f"violation={result['final_constraint_violation']:.4f}, "
                      f"AEP={result['aep_improvement_pct']:.2f}%, "
                      f"time={result['wall_time_s']:.1f}s")
    else:
        # Parallel via ProcessPoolExecutor
        work_items = [(cid, cases[cid], args.outdir) for cid in todo]
        with ProcessPoolExecutor(max_workers=args.max_parallel) as pool:
            futures = {pool.submit(_run_one, item): item[0] for item in work_items}
            for future in as_completed(futures):
                cid = futures[future]
                cid, result = future.result()
                if "error" in result:
                    failed += 1
                    print(f"  [{completed+failed}/{len(todo)}] Case {cid}: FAILED - {result['error']}")
                else:
                    completed += 1
                    print(f"  [{completed+failed}/{len(todo)}] Case {cid}: "
                          f"feasible={result['is_feasible']}, "
                          f"AEP={result['aep_improvement_pct']:.2f}%, "
                          f"time={result['wall_time_s']:.1f}s")

    elapsed = time.time() - t0
    print(f"\nDone: {completed} completed, {failed} failed, "
          f"{elapsed:.0f}s elapsed ({elapsed/3600:.1f}h)")


if __name__ == "__main__":
    main()
