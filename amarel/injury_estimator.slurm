#!/bin/bash
# [P2] train the online injury estimator (RMA student) on a trained RMA teacher, 2 DAgger rounds.
#   TEACHER=runs/course_p2rma_0/final.zip OUT=runs/injury_estimator_p2rma0.pt sbatch amarel/injury_estimator.slurm
#SBATCH -J injury_est
#SBATCH -p main
#SBATCH --requeue
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd obstacle_course
~/.conda/envs/rlq/bin/python ../tools/injury_estimator.py train --teacher $TEACHER --episodes ${EPISODES:-600} \
    --rounds ${ROUNDS:-2} --epochs ${EPOCHS:-40} --arena ${ARENA:-course} --workers $((SLURM_CPUS_PER_TASK - 1)) --out $OUT
