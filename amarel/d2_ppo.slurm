#!/bin/bash
# D2 (2026-12-06): fix the rear-foot lift and keep the course in practice. D1 (report 57): the drill
# rings improved rubble and slalom but the course got worse (Amarel validation 0/12 at full difficulty)
# and stairs got worse: the rear feet lift only 5-6 cm (front 12-17 cm), below a 9 cm riser.
# Changes vs D1:
#   - start from D1 seed 1 at 355M (best D1 course checkpoint: 10 / 8 of 12 at 0.5 / 0.75)
#   - lift_shortfall -2 (new): per-leg penalty for a too-low swing foot at mid-swing, 3x in front of
#     an edge (measured -3.7/s on the course and -6.2/s on stairs for the D1 policy at weight -5)
#   - half of the 30 simulations on the course (D1: 8), the rest mostly stairs and rubble rings
#   - drill rings step up at 70 % of 200 attempts (D1: 80 %), down below 40 % (D1: 50 %)
#   - drill and course levels start where D1 ended (stairs ring 0.65, rubble 0.7, ramp 0.75, course stairs 0.85)
#   INIT=runs/course_d1_seed1/ckpt_355005840_steps.zip STEPS=435e6 TAG=d2 sbatch amarel/d2_ppo.slurm
#SBATCH -J d2_ppo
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
TAG=${TAG:-d2}
MIX=${MIX:-'{"course": 15, "drill_stairs": 6, "drill_rubble": 5, "drill_ramp": 2, "drill_hurdles": 1, "drill_slalom": 1}'}
DIFF=${DIFF:-'{"rubble": 1.0, "hurdles": 1.0, "ramp": 1.0, "stairs": 0.85, "slalom": 1.0, "drill_rubble": 0.7, "drill_stairs": 0.65, "drill_slalom": 1.0, "drill_hurdles": 1.0, "drill_ramp": 0.75}'}
WEIGHTS=${WEIGHTS:-'{"heading_progress": 0.5, "body_alignment": 1.5, "lateral_velocity": -2.0, "orientation": -30.0, "foot_placement": -10.0, "hip_abduction": -2.0, "swing_shape": 0.5, "feet_stumble": -3.0, "progress": 4.0, "alive": -0.5, "backward": -2.0, "wall_proximity": -2.0, "lift_shortfall": -2.0}'}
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
    --pd-schedule 281e6,30e6,100,40,0,1.0 --drill-promote 200,0.7,0.4 $EXTRA
