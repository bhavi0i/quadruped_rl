"""
pick_clean_demo.py - [P3, 2026-12-07] find the cleanest run of a policy for a presentation video.

User request: "use the cleanest walk through videos for every demonstration". Runs the same
deterministic episodes record_injury.py would record (course_seed = layout, reset seed 300 + layout)
without rendering, and scores each one:

  - must not fall; on the course it must reach the goal
  - cleanness (lower = cleaner): true shin/thigh/torso contacts per second, mean body tilt (degrees),
    and action jitter (mean |a_t - a_t-1|, a twitchy gait looks bad on video)

    cd obstacle_course && python ../tools/pick_clean_demo.py <policy.zip> --arena ring --injury FR:0.0 \
        --difficulty 0 --layouts 24 --seconds 30
Prints one line per layout, best first, plus the record_injury.py layout to use.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "obstacle_course"))
sys.path.insert(0, os.path.join(ROOT, "tools"))


def run(job):
    policy, arena, diff, inj_s, layout, seconds = job
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from quadruped_env import QuadrupedCourseEnv, pd_for
    from injury_eval import parse_injury
    cfg_f = os.path.join(os.path.dirname(policy), "config.json")
    cfg = json.load(open(cfg_f)) if os.path.exists(cfg_f) else {}
    env = QuadrupedCourseEnv(arena=arena, difficulty=diff, random_start=arena == "ring", friction_model="elliptic",
                             max_steps=3000, course_seed=layout, gait_period=cfg.get("gait_period") or 0.5,
                             target_speed=cfg.get("target_speed") or 0.6, foot_scan=bool(cfg.get("foot_scan")),
                             expose_injury=bool(cfg.get("expose_injury")), injury=parse_injury(inj_s))
    if pd_for(cfg, policy):
        env.set_pd(*pd_for(cfg, policy))
    stats = policy.replace(".zip", "_vecnormalize.pkl")
    model = PPO.load(policy, device="cpu")
    norm = VecNormalize.load(stats, DummyVecEnv([lambda: env])); norm.training = False
    obs, _ = env.reset(seed=300 + layout)
    shins, tilt, jit, last = 0, [], [], None
    prog = []                                    # [NEW] along-track position every step (stalls, backing up)
    for t in range(int(seconds / 0.02)):
        a = model.predict(norm.normalize_obs(obs), deterministic=True)[0]
        if last is not None:
            jit.append(float(np.abs(a - last).mean()))
        last = a
        obs, _, term, trunc, info = env.step(a)
        shins += int(env.shin_contacts > 0)
        prog.append(float(info["x"]))
        g = obs[6:9]
        tilt.append(float(np.degrees(np.arccos(np.clip(-g[2] / (np.linalg.norm(g) + 1e-9), -1, 1)))))
        if term or trunc:
            break
    T = (t + 1) * 0.02
    # [NEW] user: "the nicest video with no pauses, errors or stumbles"
    #   stall_s: seconds (in 0.5 s windows) the robot advanced < 0.1 m; back_m: total distance walked backwards
    #   max_tilt: worst body tilt (a stumble shows as a spike); shin_n: steps with a shin/thigh/torso contact
    pr = np.array(prog)
    win = 25
    stall = sum(0.5 for i in range(0, len(pr) - win, win) if pr[i + win] - pr[i] < 0.1)
    back = float(np.clip(-np.diff(pr), 0, None).sum()) if len(pr) > 1 else 0.0
    extra = dict(stall_s=stall, back_m=round(back, 2), max_tilt=round(float(np.max(tilt)), 1), shin_n=shins)
    return dict(**extra, layout=layout, fell=bool(info["fell"]), goal=bool(info["reached_goal"]), time=round(T, 1),
                dist=round(float(env.max_x - env.start_x) if arena == "course" else float(env.max_x), 2),
                shin_per_s=round(shins / T, 2), tilt=round(float(np.mean(tilt)), 2), jitter=round(float(np.mean(jit)), 3))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("policy")
    p.add_argument("--arena", default="course", choices=["course", "ring"])
    p.add_argument("--difficulty", type=float, default=1.0)
    p.add_argument("--injury", default="healthy")
    p.add_argument("--layouts", type=int, default=12)
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--strict", action="store_true", help="[NEW] rank by stalls, stumbles and shin hits first")
    a = p.parse_args()
    jobs = [(os.path.abspath(a.policy), a.arena, a.difficulty, a.injury, l, a.seconds) for l in range(a.layouts)]
    with Pool(a.workers) as pool:
        res = pool.map(run, jobs)
    ok = [r for r in res if not r["fell"] and (r["goal"] or a.arena == "ring")]
    # cleanness: shin contacts dominate, then tilt, then jitter (each scaled to a similar range)
    old_key = lambda r: r["shin_per_s"] * 2.0 + r["tilt"] / 5.0 + r["jitter"] * 10.0 - (r["dist"] / 50.0 if a.arena == "ring" else 0)
    # [NEW] --strict: no shin hits first, then fewest stalled seconds, then least backing up, worst tilt, old score
    key = ((lambda r: (r["shin_n"] > 0, r["stall_s"], round(r["back_m"], 1), r["max_tilt"] > 15, old_key(r)))
           if a.strict else old_key)
    for r in sorted(ok, key=key) + [r for r in res if r not in ok]:
        print(("OK   " if r in ok else "skip ") + json.dumps(r))
    print("BEST", min(ok, key=key)["layout"] if ok else None)
