"""
Re-run representative cases with position recording and generate GIF animations.

Runs large_square farm (49 turbines) with beta1=0.5, beta2=0.5, seed=0
for both linear and quadratic penalties, recording per-iteration positions.

Usage:
    pixi run python make_animations.py
"""

import os
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import imageio.v2 as imageio

warnings.filterwarnings("ignore")

# Import from the parameter study script
sys.path.insert(0, os.path.dirname(__file__))
from run_parameter_study import (
    FARMS, make_boundary_and_positions, make_constraint_aggregation,
)

FIGDIR = "figures"


def run_case_with_recording(case):
    """Run a case and return (recorder, boundary, x0, y0, D)."""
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

    site = LillgrundSite()
    site.interp_method = "linear"
    wt = HornsrevV80()
    wake_model = BastankhahGaussian(site, wt)
    D = wt.diameter()

    boundary, btype, x0, y0 = make_boundary_and_positions(farm_cfg, D, case["seed"])
    n_wt = farm_cfg["n_wt"]

    dirs = np.arange(0, 360, 1)
    ws_range = np.arange(3, 25, 1)
    lw = site.local_wind(x0, y0, wd=dirs, ws=ws_range)
    freqs = lw.Sector_frequency_ilk[0, :, 0]
    As = lw.Weibull_A_ilk[0, :, 0]
    ks = lw.Weibull_k_ilk[0, :, 0]
    samps = 50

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

    aep_comp = CostModelComponent(
        input_keys=["x", "y"], n_wt=n_wt,
        cost_function=aep_func, objective=True,
        cost_gradient_function=aep_jac, maximize=True,
    )

    min_spacing_m = 2 * D
    constraint_comp = XYBoundaryConstraint(boundary, btype)
    agg_constraint = make_constraint_aggregation(
        constraint_comp, n_wt, min_spacing_m, wt, case["penalty"],
    )

    driver = EasySGDDriver(
        maxiter=maxiter,
        learning_rate=D / 5,
        beta1=case["beta1"],
        beta2=case["beta2"],
        gamma_min_factor=0.1,
        speedupSGD=True,
        sgd_thresh=0.1,
    )

    tf = TopFarmProblem(
        design_vars={"x": x0, "y": y0},
        cost_comp=aep_comp,
        constraints=agg_constraint,
        driver=driver,
        plot_comp=None,
        expected_cost=1,
    )

    tic = time.time()
    cost, state, recorder = tf.optimize()
    elapsed = time.time() - tic

    return recorder, boundary, x0, y0, D, elapsed


def make_animation(recorder, boundary, D, penalty_label, filename,
                   frame_step=10, fps=15):
    """Generate a GIF animation of turbine positions over iterations."""
    x_hist = recorder["x"]  # shape: (n_iter, n_wt)
    y_hist = recorder["y"]
    n_iter = x_hist.shape[0]

    # Boundary polygon (close it)
    bx = np.append(boundary[:, 0], boundary[0, 0])
    by = np.append(boundary[:, 1], boundary[0, 1])

    min_spacing = 2 * D

    # Determine plot limits from boundary with padding
    pad = 2 * D
    xmin, xmax = boundary[:, 0].min() - pad, boundary[:, 0].max() + pad
    ymin, ymax = boundary[:, 1].min() - pad, boundary[:, 1].max() + pad

    # Select frames
    frames = list(range(0, n_iter, frame_step))
    if frames[-1] != n_iter - 1:
        frames.append(n_iter - 1)

    images = []
    for frame_idx in frames:
        fig, ax = plt.subplots(figsize=(8, 8))

        # Draw boundary
        ax.plot(bx, by, "k-", linewidth=2, label="Boundary")
        ax.fill(bx, by, alpha=0.05, color="gray")

        # Current positions
        x = x_hist[frame_idx]
        y = y_hist[frame_idx]

        # Draw spacing circles
        for xi, yi in zip(x, y):
            circle = plt.Circle((xi, yi), min_spacing / 2, fill=False,
                                color="gray", alpha=0.2, linewidth=0.5)
            ax.add_patch(circle)

        # Draw turbines
        ax.scatter(x, y, s=40, c="#2196F3", edgecolors="black",
                   linewidths=0.5, zorder=5)

        # Show trails (last 20 frames)
        trail_start = max(0, frame_idx - 20 * frame_step)
        if frame_idx > 0:
            for wt_idx in range(x_hist.shape[1]):
                trail_x = x_hist[trail_start:frame_idx+1:frame_step, wt_idx]
                trail_y = y_hist[trail_start:frame_idx+1:frame_step, wt_idx]
                ax.plot(trail_x, trail_y, "-", color="#2196F3", alpha=0.15, linewidth=0.5)

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(f"{penalty_label} Penalty — Iteration {frame_idx}/{n_iter-1}\n"
                     f"49 turbines, beta1=0.5, beta2=0.5",
                     fontsize=12)

        # Save frame to buffer
        fig.tight_layout()
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        images.append(buf)
        plt.close(fig)

    # Write GIF
    outpath = os.path.join(FIGDIR, filename)
    imageio.mimsave(outpath, images, fps=fps, loop=0)
    print(f"  {filename} ({len(images)} frames, {n_iter} iterations)")


def main():
    os.makedirs(FIGDIR, exist_ok=True)

    cases = [
        {"farm": "large_square", "beta1": 0.5, "beta2": 0.5, "penalty": "linear", "seed": 0},
        {"farm": "large_square", "beta1": 0.5, "beta2": 0.5, "penalty": "quadratic", "seed": 0},
    ]

    for case in cases:
        pen = case["penalty"]
        print(f"Running {pen} case (large_square, b1=0.5, b2=0.5)...")
        recorder, boundary, x0, y0, D, elapsed = run_case_with_recording(case)
        print(f"  Completed in {elapsed:.1f}s, {recorder['x'].shape[0]} iterations")

        make_animation(
            recorder, boundary, D,
            penalty_label=pen.capitalize(),
            filename=f"optimization_{pen}.gif",
            frame_step=20,
            fps=12,
        )

    print(f"\nAll animations saved to {FIGDIR}/")


if __name__ == "__main__":
    main()
