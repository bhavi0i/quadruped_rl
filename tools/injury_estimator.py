"""
injury_estimator.py - [P2, 2026-12-06] estimate the injured leg online from recent motion (RMA "student").

The RMA teacher (train.py --expose-injury) reads the 4 true leg strengths. A real robot is not told
which leg is damaged, so this module estimates them from the last H control steps (0.5 s) of what the
robot can sense itself:

  - joint angles, joint speeds, body rotation rate and tilt (proprioception), the last action
  - [NEW] the tracking error of every joint: measured angle minus the commanded target
    (default pose + action_scale * action). A weak motor cannot reach its target under load, so its
    error grows; this is the "self-model mismatch" idea of papers 2 and 15 (a robot detects damage
    when its body stops responding the way its model predicts), turned into an input feature.

This is the online system identification of UP-OSI (paper 10) and the adaptation module of RMA
(paper 9): in RMA it regresses a learned latent; here, as in UP-OSI, it regresses the physical
parameters themselves (4 leg strengths), so its output is easy to show and check.

Training (on Amarel, after the teacher):
    cd obstacle_course && python ../tools/injury_estimator.py train --teacher runs/course_p2rma_0/final.zip \
        --episodes 600 --rounds 2 --workers 31 --out runs/injury_estimator.pt
  round 1: rollouts with the teacher on true strengths; round 2+: DAgger - the teacher acts on the
  estimator's own estimates (as RMA's student does), so the data covers the states the deployed
  system will visit. Injuries: random_leg_full (20 % healthy, else one leg at 0-80 %), 50 % of them
  starting mid-walk (1-10 s in), course difficulty 0.5.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "obstacle_course"))

H = 25                                   # history length (25 steps = 0.5 s at 50 Hz)
# observation layout (quadruped_env._get_obs): ang_vel 3:6, gravity 6:9, joint angle - default 10:22,
#   joint speed * 0.05 22:34, last action 34:46
ACTION_SCALE = np.tile([0.3, 0.6, 0.6], 4)   # Go1 (quadruped_env ROBOTS["go1"])


def features(obs, action=None):
    """one time step of estimator input (54 values) from a raw (un-normalized) observation."""
    q = obs[10:22]
    a = obs[34:46] if action is None else action
    err = q - ACTION_SCALE * a                  # [NEW] measured angle - commanded target (both vs default pose)
    return np.concatenate([obs[3:6], obs[6:9], q, obs[22:34], a, err * 5.0]).astype(np.float32)


def make_net(n_in):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(n_in, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(),
                         nn.Linear(128, 4), nn.Sigmoid())


class OnlineEstimator:
    """keeps the last H feature frames; estimate() returns 4 leg strengths (1 = healthy)."""

    def __init__(self, path):
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.net = make_net(ck["n_in"])
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.mean, self.std = ck["mean"], ck["std"]
        self.hist = []

    def reset(self):
        self.hist = []

    def observe(self, obs):
        f = features(obs)
        if not self.hist:
            self.hist = [f] * H
        self.hist = self.hist[1:] + [f]

    def record_action(self, action):
        pass                                     # the next observation carries the last action

    def estimate(self):
        import torch
        if not self.hist:
            return np.ones(4, np.float32)
        x = (np.concatenate(self.hist) - self.mean) / self.std
        with torch.no_grad():
            return self.net(torch.as_tensor(x[None], dtype=torch.float32))[0].numpy()


def rollout(job):
    teacher, est_path, ep, difficulty, arena = job
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from quadruped_env import QuadrupedCourseEnv, pd_for
    cfg_f = os.path.join(os.path.dirname(teacher), "config.json")
    cfg = json.load(open(cfg_f)) if os.path.exists(cfg_f) else {}
    env = QuadrupedCourseEnv(arena=arena, difficulty=difficulty, random_start=True, max_steps=1500,
                             friction_model="elliptic", course_seed=ep % 50, injury="random_leg_full",
                             injury_onset=0.5, expose_injury=True, randomize=bool(cfg.get("randomize")),
                             gait_period=cfg.get("gait_period") or 0.5, target_speed=cfg.get("target_speed") or 0.6,
                             foot_scan=bool(cfg.get("foot_scan")))
    if pd_for(cfg, teacher):
        env.set_pd(*pd_for(cfg, teacher))
    base = os.path.basename(teacher)
    stats = (teacher.replace("ckpt_", "ckpt_vecnormalize_").replace(".zip", ".pkl") if base.startswith("ckpt_")
             else teacher.replace(".zip", "_vecnormalize.pkl"))
    model = PPO.load(teacher, device="cpu")
    norm = VecNormalize.load(stats, DummyVecEnv([lambda: env]))
    norm.training = False
    est = OnlineEstimator(est_path) if est_path else None
    obs, _ = env.reset(seed=10_000 + ep)
    X, Y, hist = [], [], []
    for t in range(1500):
        f = features(obs)
        hist = [f] * H if not hist else hist[1:] + [f]
        if t >= 5:
            X.append(np.concatenate(hist)); Y.append(env.leg_strength.astype(np.float32).copy())
        o = obs.copy()
        if est is not None:
            est.observe(obs)
            o[-4:] = est.estimate()
        obs, _, term, trunc, _ = env.step(model.predict(norm.normalize_obs(o), deterministic=False)[0])
        if term or trunc:
            break
    return np.array(X[::2], np.float32), np.array(Y[::2], np.float32)


def train(a):
    import torch
    X, Y, est = [], [], None
    for rnd in range(a.rounds):
        jobs = [(a.teacher, est, rnd * 100_000 + e, a.difficulty, a.arena) for e in range(a.episodes)]
        with Pool(a.workers) as pool:
            for x, y in pool.imap_unordered(rollout, jobs, chunksize=2):
                if len(x):
                    X.append(x); Y.append(y)
        Xa, Ya = np.concatenate(X), np.concatenate(Y)
        print(f"round {rnd + 1}: {len(Xa)} samples from {len(X)} episodes", flush=True)
        mean, std = Xa.mean(0), Xa.std(0) + 1e-3
        net = make_net(Xa.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        # validation = whole held-out episodes (every 10th), so correlated steps of one episode never
        #   sit on both sides of the split
        ep_id = np.concatenate([np.full(len(x), i) for i, x in enumerate(X)])
        is_val = ep_id % 10 == 9
        val, tr = np.where(is_val)[0], np.where(~is_val)[0]
        Xt = torch.as_tensor((Xa - mean) / std); Yt = torch.as_tensor(Ya)
        for epoch in range(a.epochs):
            perm = torch.as_tensor(np.random.permutation(tr))
            for i in range(0, len(perm), 512):
                b = perm[i:i + 512]
                loss = torch.mean((net(Xt[b]) - Yt[b]) ** 2)
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                pv = net(Xt[val]).numpy()
            yv = Ya[val]
            mae = float(np.abs(pv - yv).mean())
            inj = yv.min(1) < 0.9
            leg_acc = float((pv[inj].argmin(1) == yv[inj].argmin(1)).mean()) if inj.any() else float("nan")
            healthy_ok = float((pv[~inj].min(1) > 0.8).mean()) if (~inj).any() else float("nan")
            if epoch % 5 == 0 or epoch == a.epochs - 1:
                print(f"  epoch {epoch:3d}  val MAE {mae:.3f}  injured-leg found {leg_acc:.1%}  "
                      f"healthy read as healthy {healthy_ok:.1%}", flush=True)
        torch.save(dict(state=net.state_dict(), n_in=Xa.shape[1], mean=mean, std=std, H=H,
                        metrics=dict(mae=mae, leg_accuracy=leg_acc, healthy_ok=healthy_ok, samples=len(Xa))), a.out)
        est = os.path.abspath(a.out)                 # next round: DAgger with this estimator in the loop
    print("saved", a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train"])
    p.add_argument("--teacher", required=True)
    p.add_argument("--episodes", type=int, default=600)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--difficulty", type=float, default=0.5)
    p.add_argument("--arena", default="course", choices=["course", "ring"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", required=True)
    train(p.parse_args())
