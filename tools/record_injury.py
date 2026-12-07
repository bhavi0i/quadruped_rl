"""record_injury.py - [P3, 2026-12-06] record one course run with an injured leg, for the presentation.

    cd obstacle_course && python ../tools/record_injury.py <policy.zip> <difficulty> <layout> <out_prefix> \
        [--injury FR:0.3] [--onset 5] [--input true|healthy|estimator] [--estimator est.pt] [--label "..."]

Same setup as injury_eval / checkpoint_sweep (course_seed = layout, reset seed 300 + layout,
deterministic policy). --onset S: the leg fails S seconds in. A caption in the top-left corner
names the policy, the injury and (with an estimator) the live estimate of the 4 leg strengths.
Writes <out_prefix>.mp4 and .gif.
"""
import argparse
import json
import os
import sys

import imageio.v3 as iio
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "obstacle_course"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from quadruped_env import QuadrupedCourseEnv, pd_for
from injury_eval import parse_injury


def caption(frame, lines):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.load_default(size=15)
    except TypeError:                                 # Pillow < 10.1
        font = ImageFont.load_default()
    w = max(d.textlength(l, font=font) for l in lines) + 14
    d.rectangle([0, 0, w, 19 * len(lines) + 8], fill=(20, 24, 28))
    for i, l in enumerate(lines):
        d.text((7, 5 + 19 * i), l, fill=(255, 255, 255), font=font)
    return np.asarray(im)


p = argparse.ArgumentParser()
p.add_argument("policy"); p.add_argument("difficulty", type=float); p.add_argument("layout", type=int); p.add_argument("out")
p.add_argument("--injury", default="healthy")
p.add_argument("--onset", type=float, default=0.0)
p.add_argument("--input", default="true", choices=["true", "healthy", "estimator"])
p.add_argument("--estimator", default=None)
p.add_argument("--label", default=None)
p.add_argument("--arena", default="course", choices=["course", "ring"])
p.add_argument("--seconds", type=float, default=60.0)
p.add_argument("--keep-going", action="store_true",
               help="[NEW] keep filming after a fall until --seconds (presentation clips at least 5 s long)")
p.add_argument("--no-hold", action="store_true", help="[NEW] no frozen last frame at the end (clips loop as GIFs)")
a = p.parse_args()

cfg_f = os.path.join(os.path.dirname(a.policy), "config.json")
cfg = json.load(open(cfg_f)) if os.path.exists(cfg_f) else {}
expose = bool(cfg.get("expose_injury"))
inj = parse_injury(a.injury)
env = QuadrupedCourseEnv(arena=a.arena, difficulty=a.difficulty, random_start=a.arena == "ring", render_mode="rgb_array",
                         friction_model="elliptic", max_steps=3000, course_seed=a.layout,
                         gait_period=cfg.get("gait_period") or 0.5, target_speed=cfg.get("target_speed") or 0.6,
                         foot_scan=bool(cfg.get("foot_scan")), expose_injury=expose,
                         injury=None if a.onset else inj)
if pd_for(cfg, a.policy):
    env.set_pd(*pd_for(cfg, a.policy))
base = os.path.basename(a.policy)
stats = (a.policy.replace("ckpt_", "ckpt_vecnormalize_").replace(".zip", ".pkl") if base.startswith("ckpt_")
         else a.policy.replace(".zip", "_vecnormalize.pkl"))
model = PPO.load(a.policy, device="cpu")
norm = VecNormalize.load(stats, DummyVecEnv([lambda: env])); norm.training = False
est = None
if expose and a.input == "estimator":
    from injury_estimator import OnlineEstimator
    est = OnlineEstimator(a.estimator)
obs, _ = env.reset(seed=300 + a.layout)
label = a.label or os.path.basename(os.path.dirname(a.policy))
frames, injured = [], not a.onset
for t in range(int(a.seconds / 0.02)):
    if a.onset and t == int(a.onset / 0.02):
        env._apply_injury(inj); injured = True
    o = obs.copy()
    if expose and a.input == "healthy":
        o[-4:] = 1.0
    elif est is not None:
        est.observe(obs); o[-4:] = est.estimate()
    obs, _, term, trunc, info = env.step(model.predict(norm.normalize_obs(o), deterministic=True)[0])
    if t % 2 == 0:
        lines = [label, f"injury: {a.injury if injured else 'none yet (leg fails at %.0f s)' % a.onset}",
                 f"t = {t * 0.02:4.1f} s   x = {env.max_x:4.1f} m"]
        if est is not None:
            lines.append("estimated leg strength FR FL RR RL: " + " ".join(f"{v:.2f}" for v in o[-4:]))
        frames.append(caption(env.render(), lines))
    if (term or trunc) and not (a.keep_going and info["fell"] and not trunc):
        break
print(f"{label} {a.injury} layout {a.layout} d={a.difficulty}: goal={info['reached_goal']} fell={info['fell']} "
      f"t={t * 0.02:.1f}s x={env.max_x:.2f}")
for _ in range(0 if a.no_hold else 25):
    frames.append(frames[-1])                       # hold the last frame 1 s ([NEW] skipped with --no-hold)
iio.imwrite(a.out + ".mp4", np.stack(frames), fps=25)
iio.imwrite(a.out + ".gif", np.stack([f[::2, ::2] for f in frames[::4]]), duration=80, loop=0)
