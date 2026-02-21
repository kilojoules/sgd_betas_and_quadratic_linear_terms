#!/bin/bash
#SBATCH --partition=windq
#SBATCH --job-name="beta_sweep"
#SBATCH --time=4-00:00:00
#SBATCH --ntasks-per-core 1
#SBATCH --ntasks-per-node 32
#SBATCH --nodes=1
#SBATCH --exclusive

. ~/.bashrc

pixi run --manifest-path /work/users/juqu/cluster-tradeoffs/pixi.toml \
    python run_parameter_study.py --max-parallel 10
