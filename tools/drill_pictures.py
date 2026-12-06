"""drill_pictures.py - [D1] stills of the obstacle drill rings for the docs (offscreen rendering).

    cd obstacle_course && python ../tools/drill_pictures.py ../docs/media/d1_drills

Writes overview.png (the whole world: course, walking ring and the five drill rings, from above)
and drill_<kind>.png (each ring at curriculum level 1.0 with the Go1 at a run-up spawn).
"""
import os
import sys

import imageio
import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "obstacle_course"))
import course                                          # noqa: E402
from quadruped_env import QuadrupedCourseEnv           # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else "drill_pictures"
os.makedirs(out, exist_ok=True)


def shot(model, data, lookat, distance, azimuth, elevation, w=1280, h=720):
    r = mujoco.Renderer(model, h, w)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = lookat, distance, azimuth, elevation
    r.update_scene(data, cam)
    return r.render()


m = course.build_world_with_drills(1.0)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
imageio.imwrite(os.path.join(out, "overview.png"), shot(m, d, (12, 10, 0), 62, -90, -62))
for kind in course.DRILL_KINDS:
    env = QuadrupedCourseEnv(arena="drill_" + kind, difficulty={"drill_" + kind: 1.0}, friction_model="elliptic",
                             turn_practice=0.0)
    env.reset(seed=3)
    for _ in range(25):
        env.step(np.zeros(12))
    cx, cy = env.ring_center
    a = env._ring_angle(env.data.qpos[:2])
    near = shot(env.model, env.data, env.data.qpos[:3], 3.2, np.rad2deg(a) - 150, -22)
    top = shot(env.model, env.data, (cx, cy, 0), 19, -90, -70)
    imageio.imwrite(os.path.join(out, f"drill_{kind}.png"), np.concatenate([top[:, 160:1120], near[:, 160:1120]], 1)[::2, ::2])
    print(kind, "obstacles per lap:", len(env.drill_obstacles))
