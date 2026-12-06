"""drill_eval.py - [D1] score a policy in each obstacle drill ring (deterministic policy).

    cd obstacle_course && python ../tools/drill_eval.py runs/c18s1_final.zip --levels 0.7 1.0 --episodes 4
    ... --out results/drill_eval_c18s1.json --video ../docs/media/d1_drills      # + one mp4/gif per drill

Per drill ring and curriculum level: obstacles passed per episode, pass rate per attempt (one
attempt per obstacle reached, as in the training curriculum), falls, forward speed, foot
touchdowns per second and foot stubs per second (feet pushing into an obstacle face). Each
episode starts at a run-up spawn before a random obstacle and lasts --seconds (default 40).
The run's config.json supplies gait rhythm, speed, foot sensing and joint gains, like the other tools.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "obstacle_course"))
from stable_baselines3 import PPO                                  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize   # noqa: E402

import course                                                      # noqa: E402
from quadruped_env import QuadrupedCourseEnv, pd_for               # noqa: E402


def stats_path(model):
    if "ckpt_" in os.path.basename(model):
        return model.replace("ckpt_", "ckpt_vecnormalize_").replace(".zip", ".pkl")
    return model.replace(".zip", "_vecnormalize.pkl")


def run(model_path, kinds, levels, episodes, seconds, video_dir=None):
    cfg_f = os.path.join(os.path.dirname(model_path), "config.json")
    cfg = json.load(open(cfg_f)) if os.path.exists(cfg_f) else {}
    model = PPO.load(model_path, device="cpu")
    kw = dict(friction_model=cfg.get("friction_model") or "elliptic", gait_period=cfg.get("gait_period") or 0.5,
              target_speed=cfg.get("target_speed") or 0.6, foot_scan=bool(cfg.get("foot_scan")),
              terrain_aware_swing=bool(cfg.get("terrain_aware_swing")), max_steps=int(seconds * 50),
              reward_weights={"feet_stumble": -1.0})               # makes the env count stubs
    pd = pd_for(cfg, model_path)
    out = {}
    for kind in kinds:
        for level in levels:
            env = QuadrupedCourseEnv(arena="drill_" + kind, difficulty={"drill_" + kind: level},
                                     course_seed=7919, turn_practice=0.0, **kw)
            if pd:
                env.set_pd(*pd)
                env._build(env.difficulty)
            norm = VecNormalize.load(stats_path(model_path), DummyVecEnv([lambda: env]))
            norm.training, norm.norm_reward = False, False
            passed, attempts, falls, speed, touch, stubs = [], [], 0, [], 0, 0
            frames = []
            for ep in range(episodes):
                obs, _ = env.reset(seed=1000 + ep)
                last = np.ones(4, bool)
                for t in range(env.max_steps):
                    a, _ = model.predict(norm.normalize_obs(obs[None]), deterministic=True)
                    obs, r, term, trunc, info = env.step(a[0])
                    fc = info["foot_contact"]
                    touch += int(np.sum(fc & ~last))
                    last = fc
                    stubs += int(info["reward_terms"]["feet_stumble"])
                    speed.append(info["v_fwd"])
                    if video_dir and ep == 0 and t % 2 == 0 and len(frames) < 750:
                        env.render_mode = "rgb_array"
                        frames.append(env.render())
                        env.render_mode = None
                    if term or trunc:
                        res = info["section_results"]["drill_" + kind]
                        passed.append(sum(res))
                        attempts += res
                        falls += int(info["fell"])
                        break
            secs = len(speed) / 50
            out[f"{kind}@{level}"] = dict(
                obstacles_passed=float(np.mean(passed)), pass_rate=float(np.mean(attempts)) if attempts else None,
                falls=f"{falls}/{episodes}", speed=float(np.mean(speed)),
                touchdowns_per_s=touch / secs, stubs_per_s=stubs / secs)
            r = out[f"{kind}@{level}"]
            print(f"{kind:8s} level {level:.2f}: passed {r['obstacles_passed']:4.1f}/ep  pass rate "
                  f"{(r['pass_rate'] or 0):4.0%}  falls {r['falls']}  speed {r['speed']:.2f}  "
                  f"touchdowns {r['touchdowns_per_s']:4.1f}/s  stubs {r['stubs_per_s']:4.1f}/s", flush=True)
            if frames:
                import imageio
                os.makedirs(video_dir, exist_ok=True)
                imageio.mimsave(os.path.join(video_dir, f"{kind}_{level}.mp4"), frames, fps=25)
                imageio.mimsave(os.path.join(video_dir, f"{kind}_{level}.gif"), frames[:250:2], duration=0.08, loop=0)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--kinds", nargs="+", default=list(course.DRILL_KINDS))
    p.add_argument("--levels", nargs="+", type=float, default=[0.7, 1.0])
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--seconds", type=float, default=40)
    p.add_argument("--out", default=None)
    p.add_argument("--video", default=None, help="folder for one video per drill ring and level (first episode)")
    a = p.parse_args()
    res = run(a.model, a.kinds, a.levels, a.episodes, a.seconds, a.video)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump({"model": a.model, "results": res}, open(a.out, "w"), indent=1)
