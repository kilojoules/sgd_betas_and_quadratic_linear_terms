#!/bin/bash
#SBATCH --partition=windq
#SBATCH --job-name="beta_large"
#SBATCH --time=4-00:00:00
#SBATCH --ntasks-per-core 1
#SBATCH --ntasks-per-node 32
#SBATCH --nodes=1
#SBATCH --exclusive

. ~/.bashrc

# Runs only cases not yet in results/ (skips completed ones from job 4113431)
pixi run --manifest-path /work/users/juqu/cluster-tradeoffs/pixi.toml \
    python run_parameter_study.py --max-parallel 10
