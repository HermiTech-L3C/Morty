"""Render Kestrel and Morty in their 'stand' pose for the README (needs MuJoCo with EGL or OSMesa).

    MUJOCO_GL=egl python -m tools.render              # writes Images/kestrel-and-morty.png
"""

from __future__ import annotations

import argparse
import os

import numpy as np

import robots

OUT = os.path.join(robots.profile.REPO_ROOT, "Images", "kestrel-and-morty.png")


def render(name: str, width: int = 640, height: int = 720, azimuth: float = 150.0):
    import mujoco
    p = robots.load(name)
    m = mujoco.MjModel.from_xml_path(p.model_path)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.0, 0.85]
    cam.distance, cam.azimuth, cam.elevation = 2.9, azimuth, -8.0
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
    m.vis.global_.offheight = max(m.vis.global_.offheight, height)
    with mujoco.Renderer(m, height, width) as r:
        r.update_scene(d, camera=cam)
        return r.render()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    from PIL import Image
    images = [render(n) for n in ("kestrel", "morty")]
    Image.fromarray(np.concatenate(images, axis=1)).save(a.out, optimize=True)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
