#!/bin/bash
# D1 (2026-12-05): obstacle drill rings. Group request: the robot crosses the course with quick, tiny
# steps and stumbles over obstacles instead of reading the terrain and choosing its steps. Like the
# walking ring taught walls (E10: practise the exact situation), each obstacle type now has its own
# walled practice ring beside the course (course.drill_xml): 5-16 obstacles of ONE type per 38 m lap,
# random sizes (0.6-1.15 x the ring's level), random spacing and new layouts every few episodes.
# The 30 parallel simulations are split between the full course (8) and the five drill rings (22),
# so one policy learns every obstacle and keeps the course in practice. Each drill ring has its own
# curriculum level (start 0.7; +0.05 at >= 80 % of 200 obstacle attempts passed, -0.05 below 50 %).
# Everything else is C18 seed 1 (soft joints kp 40 / kd 1, 0.7 s cycle at 0.5 m/s, foot sensing,
# robustness randomization, the C16 course rewards); the only addition is +5 per drill obstacle passed.
#   INIT=runs/course_c18_seed1/final.zip STEPS=411e6 TAG=d1 sbatch amarel/drill_ppo.slurm
#SBATCH -J drill_ppo
#SBATCH -p main
#SBATCH --requeue
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --mem=48G
#SBATCH -t 48:00:00
#SBATCH --array=0-2
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err

set -e
SEED=${SLURM_ARRAY_TASK_ID:-0}
INIT=${INIT:?set INIT to the course policy to continue, e.g. runs/course_c18_seed1/final.zip}
STEPS=${STEPS:?set STEPS (total, e.g. init steps + 60e6)}
TAG=${TAG:-d1}
MIX=${MIX:-'{"course": 8, "drill_rubble": 5, "drill_stairs": 5, "drill_slalom": 4, "drill_hurdles": 4, "drill_ramp": 4}'}
DIFF=${DIFF:-'{"rubble": 1.0, "hurdles": 1.0, "ramp": 1.0, "stairs": 1.0, "slalom": 1.0, "drill_rubble": 0.7, "drill_stairs": 0.7, "drill_slalom": 0.7, "drill_hurdles": 0.7, "drill_ramp": 0.7}'}
WEIGHTS=${WEIGHTS:-'{"heading_progress": 0.5, "body_alignment": 1.5, "lateral_velocity": -2.0, "orientation": -30.0, "foot_placement": -10.0, "hip_abduction": -2.0, "swing_shape": 0.5, "feet_stumble": -3.0, "progress": 4.0, "alive": -0.5, "backward": -2.0, "wall_proximity": -2.0}'}
EXTRA=${EXTRA:-}
ENVS=$((SLURM_CPUS_PER_TASK - 2))
PY=~/.conda/envs/rlq/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

cd obstacle_course
echo "host=$(hostname) job=$SLURM_JOB_ID seed=$SEED init=$INIT restart=${SLURM_RESTART_COUNT:-0}"
$PY train.py --arena course --arena-mix "$MIX" --steps $STEPS --envs $ENVS --seed $SEED \
    --out runs/course_${TAG}_seed${SEED} --init-from $INIT --torch-threads 2 --difficulty "$DIFF" \
    --max-steps 3000 --section-curriculum --reward-weights "$WEIGHTS" \
    --turn-practice 0.25 --drill-turn-practice 0.1 --spawn-offset 0.15 \
    --section-weights '{"stairs": 3, "rubble": 3, "hurdles": 2}' \
    --friction-model elliptic --terrain-relative-tilt --terrain-aware-swing --motion-gate 0.5 \
    --foot-graze-radius 0.04 --obstacle-style 0.25 --ent-coef 0.003 --learning-rate 1e-4 \
    --gait-period 0.7 --target-speed 0.5 --foot-scan --randomize \
    --pd-schedule 281e6,30e6,100,40,0,1.0 $EXTRA
