#!/bin/bash
# [P2] Phase 2: adapt the healthy course policy (C16 seed 1, 281M, 9/12 at full difficulty) to an injured leg.
# Two methods, same rewards and course settings as C16; the course curriculum restarts at 0.5 per section
# because the injured robot cannot start at full difficulty.
#   fine-tune (one specialist policy per injury, the outline's "fine-tune on the injured robot"):
#     INIT=runs/course_c16_seed1/ckpt_281025720_steps.zip INJURIES='{"FR": 0.3}|{"FR": 0.0}' TAG=p2ft STEPS=341e6 sbatch --array=0-1 amarel/injury_ppo.slurm
#   RMA teacher (one policy for every leg and strength, told the leg strengths; papers 9, 10, 11; injuries
#   also start mid-walk, paper 3):
#     INIT=runs/c16s1_281M_inj.zip INJURIES=random_leg_full EXTRA="--expose-injury --injury-onset 0.5" TAG=p2rma STEPS=361e6 sbatch --array=0-1 amarel/injury_ppo.slurm
#   limp leg on the flat walking ring (ARENA=ring): see EXPERIMENT_LOG "P2-FT ring"
#SBATCH -J injury_ppo
#SBATCH -p main
#SBATCH --requeue
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --mem=48G
#SBATCH -t 48:00:00
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err

set -e
I=${SLURM_ARRAY_TASK_ID:-0}
INIT=${INIT:?set INIT}
STEPS=${STEPS:?set STEPS (total)}
TAG=${TAG:?set TAG}
IFS='|' read -ra LIST <<< "${INJURIES:?set INJURIES}"
if [ ${#LIST[@]} -gt 1 ]; then INJ=${LIST[$I]}; SEED=0; else INJ=${LIST[0]}; SEED=$I; fi
DIFF=${DIFF:-'{"rubble": 0.5, "hurdles": 0.5, "ramp": 0.5, "stairs": 0.5, "slalom": 0.5}'}
WEIGHTS=${WEIGHTS:-'{"heading_progress": 0.5, "body_alignment": 1.5, "lateral_velocity": -2.0, "orientation": -30.0, "foot_placement": -10.0, "hip_abduction": -2.0, "swing_shape": 0.5, "feet_stumble": -3.0, "progress": 4.0, "alive": -0.5, "backward": -2.0, "wall_proximity": -2.0}'}
ENVS=$((SLURM_CPUS_PER_TASK - 2))
PY=~/.conda/envs/rlq/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd obstacle_course
echo "host=$(hostname) job=$SLURM_JOB_ID task=$I injury=$INJ seed=$SEED init=$INIT restart=${SLURM_RESTART_COUNT:-0}"
$PY train.py --arena ${ARENA:-course} --steps $STEPS --envs $ENVS --seed $SEED --injury "$INJ" \
    --out runs/course_${TAG}_${I} --init-from $INIT --torch-threads 2 --difficulty "$DIFF" \
    --max-steps 3000 --section-curriculum --reward-weights "$WEIGHTS" \
    --turn-practice 0.25 --spawn-offset 0.15 --section-weights '{"stairs": 3, "rubble": 3, "hurdles": 2}' \
    --friction-model elliptic --terrain-relative-tilt --terrain-aware-swing --motion-gate 0.5 \
    --foot-graze-radius 0.04 --obstacle-style 0.25 --ent-coef 0.003 --learning-rate 1e-4 $EXTRA
