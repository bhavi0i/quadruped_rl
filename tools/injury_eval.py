"""
injury_eval.py - [P1/P2/P3, 2026-12-06] the injured-leg test: one policy, many injuries, the course benchmark.

    python tools/injury_eval.py --model obstacle_course/runs/course_c16_seed1/ckpt_281025720_steps.zip \
        --injuries healthy FR:0 FR:0.3 FR:0.6 FL:0 ... --difficulties 1.0 --layouts 12 --workers 31 \
        --out results/injury_baseline_c16.json

Each cell: the same fixed course layouts as checkpoint_sweep (course_seed = layout, deterministic
policy), the injury applied from the start (or --onset S seconds in: the leg fails mid-walk).
Reports goals, mean distance (max x), falls and, with --onset, how far the robot walked after the
injury started.

Policies trained with --expose-injury read the 4 leg strengths in their observation. --injury-input
chooses what they get:
  true       the simulator's real strengths (RMA "teacher" / oracle)
  healthy    always 1,1,1,1 (the policy is not told; a "blind" test)
  estimator  the output of tools/injury_estimator.py (RMA "student" / UP-OSI: estimated online from the
             last 0.5-1 s of joint motion), --estimator <file.pt>
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "obstacle_course"))
sys.path.insert(0, os.path.join(ROOT, "tools"))


def parse_injury(s):
    if s == "healthy":
        return {}
    leg, strength = s.split(":")
    return {leg: float(strength)}


def run_cell(job):
    model_path, inj_s, diff, layout, onset, mode, est_path, arena = job
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from quadruped_env import QuadrupedCourseEnv, pd_for

    cfg_f = os.path.join(os.path.dirname(model_path), "config.json")
    cfg = json.load(open(cfg_f)) if os.path.exists(cfg_f) else {}
    expose = bool(cfg.get("expose_injury"))
    base = os.path.basename(model_path)
    stats = (model_path.replace("ckpt_", "ckpt_vecnormalize_").replace(".zip", ".pkl") if base.startswith("ckpt_")
             else model_path.replace(".zip", "_vecnormalize.pkl"))
    inj = parse_injury(inj_s)
    # [P3] arena "ring": 60 s on the flat walking ring, distance = metres along the track (no goal)
    env = QuadrupedCourseEnv(arena=arena, difficulty=diff, random_start=arena == "ring", max_steps=3000,
                             friction_model="elliptic", course_seed=layout,
                             gait_period=cfg.get("gait_period") or 0.5, target_speed=cfg.get("target_speed") or 0.6,
                             foot_scan=bool(cfg.get("foot_scan")), expose_injury=expose,
                             injury=None if onset else inj)
    if pd_for(cfg, model_path):
        env.set_pd(*pd_for(cfg, model_path))
    model = PPO.load(model_path, device="cpu")
    norm = VecNormalize.load(stats, DummyVecEnv([lambda: env]))
    norm.training = False
    est = None
    if expose and mode == "estimator":
        from injury_estimator import OnlineEstimator
        est = OnlineEstimator(est_path)
    obs, _ = env.reset(seed=300 + layout)
    onset_step = int(onset / 0.02) if onset else None
    x_at_onset, est_trace = None, []
    for t in range(3000):
        if onset_step is not None and t == onset_step:
            env._apply_injury(inj)                   # the leg fails now
            x_at_onset = float(env.max_x)
        o = obs.copy()
        if expose and mode == "healthy":
            o[-4:] = 1.0
        elif est is not None:
            est.observe(obs)
            o[-4:] = est.estimate()
            if t % 25 == 0:
                est_trace.append([round(float(v), 2) for v in o[-4:]])
        obs, _, term, trunc, info = env.step(model.predict(norm.normalize_obs(o), deterministic=True)[0])
        if est is not None:
            est.record_action(env.last_action)
        if term or trunc:
            break
    out = dict(injury=inj_s, difficulty=diff, layout=layout, goal=bool(info.get("reached_goal")),
               fell=bool(info["fell"]), distance=round(float(env.max_x), 2), time=round((t + 1) * 0.02, 1),
               sections=int(info.get("sections_cleared", 0)))
    if onset:
        out["after_onset_m"] = round(float(env.max_x) - (x_at_onset if x_at_onset is not None else env.max_x), 2)
    if est_trace:
        out["estimate_trace"] = est_trace
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--injuries", nargs="+",
                   default=["healthy"] + [f"{l}:{s}" for l in ("FR", "FL", "RR", "RL") for s in (0.0, 0.3, 0.6)])
    p.add_argument("--difficulties", nargs="+", type=float, default=[1.0])
    p.add_argument("--layouts", type=int, default=12)
    p.add_argument("--onset", type=float, default=0.0, help="injury starts this many seconds in (0 = from the start)")
    p.add_argument("--injury-input", default="true", choices=["true", "healthy", "estimator"])
    p.add_argument("--estimator", default=None)
    p.add_argument("--arena", default="course", choices=["course", "ring"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    jobs = [(a.model, i, d, l, a.onset, a.injury_input, a.estimator, a.arena)
            for i in a.injuries for d in a.difficulties for l in range(a.layouts)]
    with Pool(a.workers) as pool:
        rows = pool.map(run_cell, jobs, chunksize=1)
    summary = {}
    for i in a.injuries:
        for d in a.difficulties:
            r = [x for x in rows if x["injury"] == i and x["difficulty"] == d]
            s = dict(goals=sum(x["goal"] for x in r), falls=sum(x["fell"] for x in r), episodes=len(r),
                     mean_distance=round(sum(x["distance"] for x in r) / len(r), 2),
                     mean_sections=round(sum(x["sections"] for x in r) / len(r), 2))
            if a.onset:
                s["mean_after_onset_m"] = round(sum(x["after_onset_m"] for x in r) / len(r), 2)
            summary[f"{i}@{d}"] = s
            print(f"{i:9s} d={d:<4}  goals {s['goals']:2d}/{len(r)}  falls {s['falls']:2d}  "
                  f"dist {s['mean_distance']:5.1f} m  sections {s['mean_sections']:.1f}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(model=a.model, arena=a.arena, onset=a.onset, injury_input=a.injury_input, estimator=a.estimator,
                   summary=summary, rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
