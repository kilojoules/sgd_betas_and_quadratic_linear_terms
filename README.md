# SGD Adam Parameter Study: Linear vs Quadratic Spacing Penalties in TopFarm2

A 1,300+ case parameter study comparing **linear** and **quadratic** spacing constraint penalties across Adam optimizer beta values and wind farm configurations using [TopFarm2](https://topfarm.pages.windenergy.dtu.dk/TopFarm2/).

## Study Setup

**Optimizer:** Adam SGD (TopFarm2's `EasySGDDriver`)
**Wake model:** Bastankhah Gaussian (PyWake) with Lillgrund wind resource
**Turbine:** Vestas V80 (80 m rotor diameter)

### Parameter Grid

| Parameter | Values |
|-----------|--------|
| **beta1** (momentum) | 0.0, 0.1, 0.3, 0.5, 0.7, 0.9 |
| **beta2** (RMSprop) | 0.0, 0.1, 0.2, 0.5, 0.8, 0.999 |
| **Penalty** | Linear, Quadratic |
| **Seeds** | 0, 1, 2 |

### Farm Configurations

| Size | Turbines | Shapes | Max Iterations |
|------|----------|--------|----------------|
| Small | 9 | square, elongated | 400 |
| Medium | 25 | square, elongated, irregular | 1,000 |
| Large | 49 | square, irregular | 2,000 |

**Spacing constraint:** Minimum 2D (160 m) between turbines
**Boundary shapes:** Square, 3:1 elongated corridor, irregular convex pentagon

### Constraint Penalty Functions

Both penalties enforce the same spacing and boundary constraints but differ in how violations are penalized:

- **Linear:** `sum(-sep_violations) + sum(boundary_violations²)` — constant gradient pushes turbines out of violation
- **Quadratic:** `sum(sep_violations²) + sum(boundary_violations²)` — gradient proportional to violation magnitude

## Key Findings

### 1. Linear penalty dominates feasibility

Linear penalty achieves higher feasibility rates across all farm sizes and nearly all beta combinations.

![Feasibility Heatmaps](figures/feasibility_heatmaps.png)

The difference is most dramatic at **beta2 = 0.999** (Adam's default), where linear achieves 100% feasibility but quadratic drops to 17–43%. Linear's constant-magnitude gradient prevents the RMSprop denominator from shrinking the effective constraint step size.

### 2. Matched pair analysis: linear never loses

In 669 matched pairs (same farm, betas, seed), comparing linear vs quadratic:

- **Linear feasible, quadratic not:** 100 pairs (14.9%)
- **Quadratic feasible, linear not:** 0 pairs (0.0%)
- **Both feasible:** 390 pairs — linear gives better AEP 62.8% of the time

![Matched Pairs](figures/matched_pairs.png)

### 3. Feasibility gap scales with farm size and beta values

![Feasibility by Size](figures/feasibility_by_size.png)

The linear advantage is largest for small farms (+20.4% gap) and high momentum (beta1 = 0.9: +22.2% gap). The gap essentially vanishes for moderate beta2 values (0.2–0.8) but explodes at the extremes.

![Feasibility vs Beta](figures/feasibility_vs_beta.png)

### 4. AEP improvement is similar when both succeed

Among feasible runs, AEP improvements are comparable:

![AEP Heatmaps](figures/aep_heatmaps.png)

Average AEP difference in the "safe zone" (both 100% feasible): **−0.19%** (linear slightly better). The quadratic penalty's smooth gradients do not translate into meaningfully better layouts.

## Recommended Defaults

![Recommended Defaults](figures/recommended_defaults.png)

**Top recommendation: `linear` penalty with `beta1=0.7`, `beta2=0.8`**
- 100% feasibility across all farm configurations and seeds
- 16.18% average AEP improvement
- Score (feasibility × AEP) = 16.18

Best beta values vary slightly by farm size:
- **Large farms (49 wt):** beta1=0.3, beta2=0.5
- **Medium farms (25 wt):** beta1=0.7, beta2=0.5
- **Small farms (9 wt):** beta1=0.7, beta2=0.8

**Key takeaway:** Avoid beta2=0.999 (Adam's default) with quadratic penalty — it causes widespread infeasibility. With linear penalty, beta2=0.999 works fine.

## Animations

Optimization of 49 turbines in a square boundary (`large_square`, beta1=0.5, beta2=0.5, seed=0). Gray circles show the minimum spacing constraint (2D = 160 m).

| Linear Penalty | Quadratic Penalty |
|:-:|:-:|
| ![Linear](figures/optimization_linear.gif) | ![Quadratic](figures/optimization_quadratic.gif) |

## How to Reproduce

### Results analysis and plotting (no TopFarm needed)

```bash
# Install dependencies
pixi install

# Generate all static figures
pixi run python make_plots.py

# Run text-based analysis
pixi run python analyze_results.py
pixi run python deep_analysis.py
```

### Re-running optimizations (requires TopFarm2 environment)

The parameter study and animations require TopFarm2 and PyWake. These were run using a separate pixi environment with `topfarm` and `py-wake` as conda-forge dependencies:

```bash
# Run the full parameter study (1,300+ cases, ~days on a cluster)
pixi run python run_parameter_study.py --max-parallel 10

# Generate animation GIFs (re-runs 2 large cases, ~15 min)
pixi run python make_animations.py
```

### Project structure

```
├── run_parameter_study.py   # Main parameter sweep (generates results/)
├── analyze_results.py       # Text-based results summary
├── deep_analysis.py         # Deep dive into linear vs quadratic
├── make_plots.py            # Generate figures/ (static plots)
├── make_animations.py       # Generate figures/ (GIF animations)
├── results/                 # 1,300+ JSON result files
├── figures/                 # Generated plots and animations
└── TopFarm2/                # Local TopFarm2 library
```
