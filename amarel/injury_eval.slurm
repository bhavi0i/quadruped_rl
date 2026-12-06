#!/bin/bash
# [P1/P3] injured-leg test of one policy on the course benchmark (tools/injury_eval.py).
#   MODEL=obstacle_course/runs/course_c16_seed1/ckpt_281025720_steps.zip OUT=results/injury_baseline_c16.json sbatch amarel/injury_eval.slurm
#   optional: INJURIES="healthy FR:0 FR:0.3" DIFFS="0.5 1.0" ONSET=5 INPUT=estimator EST=results/est.pt
#SBATCH -J injury_eval
#SBATCH -p main
#SBATCH --requeue
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
~/.conda/envs/rlq/bin/python tools/injury_eval.py --model $MODEL ${INJURIES:+--injuries $INJURIES} \
    --difficulties ${DIFFS:-0.5 1.0} --layouts ${LAYOUTS:-12} --onset ${ONSET:-0} \
    --arena ${ARENA:-course} --injury-input ${INPUT:-true} ${EST:+--estimator $EST} --workers $((SLURM_CPUS_PER_TASK - 1)) --out $OUT
