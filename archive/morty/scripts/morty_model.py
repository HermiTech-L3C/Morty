#!/usr/bin/env python3
"""Generate android/app/src/main/tulpa/models/morty.xml: Morty Mk II.

Morty Mk II follows the 2026-12 reference render: a slim armoured humanoid with light-grey
shell plates over a black mechanical frame, black joint drums, blue light strips, a
hexagonal lower-chest plate and a black visor with two vertical eye slits.

    python3 scripts/morty_model.py            # rewrite the model
    python3 scripts/morty_model.py --check    # also load it with MuJoCo and print stats

Leg joints use the "leg" class (armature 0.6 kg·m², damping 2.5): the reflected rotor inertia
and gear friction of geared actuators, which also keeps the 100 Hz joint servo stiff and stable.
Soles have torsional friction (condim 4) and contacts use elliptic cones.

Kinematics are kept walking-friendly: hip yaw, roll and pitch axes meet at one hip point,
ankle pitch and roll meet at one ankle point, thigh and shin are both 0.40 m. That is what
std/walker's analytic leg IK assumes.
"""
import math
import pathlib
import sys

OUT = pathlib.Path(__file__).resolve().parents[1] / "android/app/src/main/tulpa/models/morty.xml"

THIGH = 0.40
SHIN = 0.40
ANKLE_H = 0.07           # ankle axis above the sole
HIP_Y = 0.095            # lateral hip offset from pelvis centre
HIP_Z = -0.10            # hip point below the pelvis origin
FOOT_X = 0.035           # sole centre ahead of the ankle
FOOT_HL, FOOT_HW = 0.115, 0.06

# Walk-ready stance: knees bent so the pelvis can move without the legs locking straight.
STAND_KNEE = 0.50
STAND_HIP = -0.25
STAND_ANKLE = -0.25
ARM_PITCH, ARM_ROLL, ELBOW = 0.10, 0.12, -0.35


def f(*v):
    return " ".join(f"{x:.4g}" for x in v)


def mesh_tapered_box(name, x0, x1, y0, y1, z):
    """A box whose cross-section shrinks from (x0, y0) half-extents at -z to (x1, y1) at +z."""
    v = []
    for zz, hx, hy in ((-z, x0, y0), (z, x1, y1)):
        for sx in (-1, 1):
            for sy in (-1, 1):
                v += [sx * hx, sy * hy, zz]
    return f'    <mesh name="{name}" vertex="{f(*v)}"/>'


def mesh_hex_plate(name, w, h, notch, t):
    """Hexagonal prism, face toward +x: width 2w, height 2h, pointed sides start at w-notch."""
    pts = [(w, 0), (w - notch, h), (-(w - notch), h), (-w, 0), (-(w - notch), -h), (w - notch, -h)]
    v = []
    for x in (-t, t):
        for y, z in pts:
            v += [x, y, z]
    return f'    <mesh name="{name}" vertex="{f(*v)}"/>'


def mesh_wedge_plate(name, hl, hw_top, hw_bot, t):
    """Flat plate (thickness 2t along x) that is wider at the top than the bottom (in y)."""
    v = []
    for x in (-t, t):
        for y, z in ((hw_top, hl), (-hw_top, hl), (hw_bot, -hl), (-hw_bot, -hl)):
            v += [x, y, z]
    return f'    <mesh name="{name}" vertex="{f(*v)}"/>'


def assets():
    return "\n".join([
        '    <texture type="skybox" builtin="gradient" rgb1="0.04 0.06 0.10" rgb2="0.0 0.0 0.02" width="512" height="512"/>',
        '    <texture name="grid" type="2d" builtin="checker" rgb1="0.07 0.09 0.12" rgb2="0.05 0.06 0.08" mark="edge" markrgb="0.0 0.75 0.85" width="512" height="512"/>',
        '    <material name="floor" texture="grid" texrepeat="10 10" reflectance="0.04"/>',
        '    <material name="shell" rgba="0.71 0.72 0.77 1" specular="0.35" shininess="0.5"/>',
        '    <material name="frame" rgba="0.10 0.105 0.12 1" specular="0.35" shininess="0.5"/>',
        '    <material name="drum" rgba="0.045 0.047 0.055 1" specular="0.6" shininess="0.8"/>',
        '    <material name="face" rgba="0.015 0.017 0.022 1" specular="0.9" shininess="0.95"/>',
        '    <material name="glow" rgba="0.10 0.50 1.0 1" emission="1"/>',
        '    <material name="seam" rgba="0.20 0.21 0.24 1" specular="0.4"/>',
        '    <material name="bolt" rgba="0.30 0.31 0.34 1" specular="0.8"/>',
        mesh_hex_plate("hex_chest", 0.085, 0.062, 0.035, 0.009),
        mesh_tapered_box("chest_upper", 0.085, 0.075, 0.16, 0.175, 0.07),
        mesh_tapered_box("shoulder_pad", 0.06, 0.05, 0.052, 0.045, 0.055),
        mesh_tapered_box("pelvis_plate", 0.012, 0.012, 0.055, 0.085, 0.045),
        mesh_wedge_plate("thigh_plate", 0.15, 0.062, 0.05, 0.016),
        mesh_wedge_plate("shin_plate", 0.15, 0.052, 0.038, 0.014),
        mesh_tapered_box("forearm_plate", 0.034, 0.042, 0.03, 0.038, 0.09),
        mesh_tapered_box("upperarm_plate", 0.036, 0.04, 0.034, 0.038, 0.075),
        mesh_tapered_box("toe_cap", 0.045, 0.03, 0.058, 0.05, 0.022),
    ])


def drum(name, pos, r, hl, axis="0 1 0"):
    return f'<geom name="{name}" class="vis" type="cylinder" pos="{pos}" zaxis="{axis}" size="{r} {hl}" material="drum"/>'


def strip(name, pos, size, axis=None):
    za = f' zaxis="{axis}"' if axis else ""
    return f'<geom name="{name}" class="vis" type="box" pos="{pos}" size="{size}"{za} material="glow"/>'


def leg(side, sgn, ind):
    s = side
    p = []
    a = p.append
    a(f'{ind}<body name="{s}_thigh" pos="0 {f(sgn * HIP_Y)} {f(HIP_Z)}">')
    i = ind + "  "
    a(f'{i}<joint name="{s}_hip_z" class="leg" axis="0 0 1" range="-30 30"/>')
    a(f'{i}<joint name="{s}_hip_x" class="leg" axis="1 0 0" range="{"-25 40" if sgn > 0 else "-40 25"}"/>')
    a(f'{i}<joint name="{s}_hip_y" class="leg" axis="0 1 0" range="-115 40"/>')
    a(f'{i}<geom name="{s}_thigh_geom" class="col" type="capsule" fromto="0 0 -0.03 0 0 {f(-THIGH + 0.05)}" size="0.05" mass="5.5" material="frame"/>')
    a(f'{i}' + drum(f"{s}_hip_drum", "0 0 0", 0.062, 0.05))
    a(f'{i}' + drum(f"{s}_hip_cap", f"0 {f(sgn * 0.052)} 0", 0.045, 0.006))
    a(f'{i}<geom name="{s}_thigh_plate" class="vis" type="mesh" mesh="thigh_plate" pos="0.05 {f(sgn * 0.006)} -0.2" material="shell"/>')
    a(f'{i}<geom name="{s}_thigh_side" class="vis" type="box" pos="0 {f(sgn * 0.052)} -0.2" size="0.05 0.012 0.13" material="shell"/>')
    a(f'{i}' + strip(f"{s}_thigh_slot", f"0.067 {f(sgn * 0.006)} -0.2", "0.002 0.007 0.045"))
    a(f'{i}<geom name="{s}_thigh_bolt" class="vis" type="sphere" pos="0.068 {f(sgn * 0.04)} -0.08" size="0.007" material="bolt"/>')
    # shin
    a(f'{i}<body name="{s}_shin" pos="0 0 {f(-THIGH)}">')
    j = i + "  "
    a(f'{j}<joint name="{s}_knee" class="leg" axis="0 1 0" range="-2 145"/>')
    a(f'{j}<geom name="{s}_shin_geom" class="col" type="capsule" fromto="0 0 -0.04 0 0 {f(-SHIN + 0.05)}" size="0.042" mass="3.5" material="frame"/>')
    a(f'{j}' + drum(f"{s}_knee_drum", "0 0 0", 0.058, 0.052))
    a(f'{j}' + drum(f"{s}_knee_cap", f"0 {f(sgn * 0.054)} 0", 0.04, 0.005))
    a(f'{j}<geom name="{s}_shin_plate" class="vis" type="mesh" mesh="shin_plate" pos="0.045 0 -0.2" material="shell"/>')
    a(f'{j}<geom name="{s}_calf" class="vis" type="box" pos="-0.03 0 -0.16" size="0.022 0.038 0.11" material="shell"/>')
    a(f'{j}' + strip(f"{s}_shin_strip", f"0.06 {f(sgn * 0.028)} -0.24", "0.002 0.004 0.06"))
    a(f'{j}' + strip(f"{s}_shin_slot", "0.06 0 -0.12", "0.002 0.006 0.025"))
    # foot
    a(f'{j}<body name="{s}_foot" pos="0 0 {f(-SHIN)}">')
    k = j + "  "
    a(f'{k}<joint name="{s}_ankle_y" class="leg" axis="0 1 0" range="-50 50"/>')
    a(f'{k}<joint name="{s}_ankle_x" class="leg" axis="1 0 0" range="-30 30"/>')
    a(f'{k}<geom name="{s}_foot_geom" class="sole" type="box" pos="{f(FOOT_X)} 0 {f(-ANKLE_H + 0.015)}" size="{f(FOOT_HL)} {f(FOOT_HW)} 0.015" mass="1.2" material="frame"/>')
    a(f'{k}' + drum(f"{s}_ankle_drum", "0 0 0", 0.042, 0.045))
    a(f'{k}<geom name="{s}_ankle_block" class="vis" type="box" pos="0 0 -0.03" size="0.035 0.04 0.022" material="frame"/>')
    a(f'{k}<geom name="{s}_toe_cap" class="vis" type="mesh" mesh="toe_cap" pos="0.09 0 -0.03" material="shell"/>')
    a(f'{k}<geom name="{s}_heel_cap" class="vis" type="box" pos="-0.055 0 -0.035" size="0.03 0.05 0.02" material="shell"/>')
    a(f'{k}<site name="{s}_ankle_site" pos="0 0 0" size="0.012" rgba="0.1 0.6 1 1"/>')
    a(f'{k}<site name="{s}_toe" pos="{f(FOOT_X + FOOT_HL - 0.015)} 0 {f(-ANKLE_H + 0.005)}" size="0.012" rgba="0.1 0.6 1 0.5"/>')
    a(f'{k}<site name="{s}_heel" pos="{f(FOOT_X - FOOT_HL + 0.015)} 0 {f(-ANKLE_H + 0.005)}" size="0.012" rgba="0.1 0.6 1 0.5"/>')
    a(f'{j}</body>')
    a(f'{i}</body>')
    a(f'{ind}</body>')
    return "\n".join(p)


def hand(s, sgn, ind):
    """Palm plus a curling finger set (one tendon-free hinge): palm faces the body."""
    p = []
    a = p.append
    a(f'{ind}<body name="{s}_hand" pos="0 0 -0.25">')
    i = ind + "  "
    a(f'{i}<site name="{s}_wrist_site" pos="0 0 0.01" size="0.01"/>')
    a(f'{i}<geom name="{s}_wrist" class="vis" type="cylinder" size="0.032 0.012" material="drum"/>')
    a(f'{i}<geom name="{s}_palm" class="col" type="box" pos="0 0 -0.045" size="0.035 0.016 0.035" mass="0.4" material="frame"/>')
    a(f'{i}<geom name="{s}_thumb" class="vis" type="capsule" fromto="0.03 {f(-sgn * 0.012)} -0.03 0.05 {f(-sgn * 0.03)} -0.07" size="0.008" material="frame"/>')
    a(f'{i}<body name="{s}_fingers" pos="0 {f(-sgn * 0.004)} -0.08">')
    j = i + "  "
    a(f'{j}<joint name="{s}_grip" axis="{f(sgn * 1.0)} 0 0" range="0 95"/>')
    for n, x in enumerate((-0.024, -0.008, 0.008, 0.024)):
        ln = 0.055 if n in (1, 2) else 0.048
        a(f'{j}<geom name="{s}_finger{n}" class="vis" type="capsule" fromto="{f(x)} 0 0 {f(x)} {f(-sgn * 0.01)} {f(-ln)}" size="0.0075" material="frame"/>')
    a(f'{j}<geom name="{s}_finger_mass" class="col" type="box" pos="0 0 -0.025" size="0.03 0.008 0.025" mass="0.1" rgba="0 0 0 0"/>')
    a(f'{i}</body>')
    a(f'{ind}</body>')
    return "\n".join(p)


def arm(s, sgn, ind):
    p = []
    a = p.append
    a(f'{ind}<body name="{s}_upper_arm" pos="0 {f(sgn * 0.215)} 0.30">')
    i = ind + "  "
    a(f'{i}<joint name="{s}_shoulder_y" axis="0 1 0" range="-160 60"/>')
    a(f'{i}<joint name="{s}_shoulder_x" axis="1 0 0" range="{"-10 110" if sgn > 0 else "-110 10"}"/>')
    a(f'{i}<joint name="{s}_shoulder_z" axis="0 0 1" range="-80 80"/>')
    a(f'{i}<geom name="{s}_upper_arm_geom" class="col" type="capsule" fromto="0 0 -0.04 0 0 -0.24" size="0.035" mass="1.8" material="frame"/>')
    a(f'{i}' + drum(f"{s}_shoulder_drum", "0 0 0", 0.052, 0.045))
    a(f'{i}<geom name="{s}_shoulder_pad" class="vis" type="mesh" mesh="shoulder_pad" pos="0 {f(sgn * 0.022)} 0.012" material="shell"/>')
    a(f'{i}' + strip(f"{s}_shoulder_light", f"0 {f(sgn * 0.072)} -0.005", "0.012 0.002 0.004"))
    a(f'{i}<geom name="{s}_upperarm_plate" class="vis" type="mesh" mesh="upperarm_plate" pos="0 0 -0.14" material="shell"/>')
    a(f'{i}' + strip(f"{s}_upperarm_strip", f"0 {f(sgn * 0.04)} -0.13", "0.004 0.002 0.035"))
    a(f'{i}<body name="{s}_forearm" pos="0 0 -0.27">')
    j = i + "  "
    a(f'{j}<joint name="{s}_elbow" axis="0 1 0" range="-145 0"/>')
    a(f'{j}<geom name="{s}_forearm_geom" class="col" type="capsule" fromto="0 0 -0.03 0 0 -0.21" size="0.03" mass="1.2" material="frame"/>')
    a(f'{j}' + drum(f"{s}_elbow_drum", "0 0 0", 0.042, 0.04))
    a(f'{j}<geom name="{s}_forearm_plate" class="vis" type="mesh" mesh="forearm_plate" pos="0 0 -0.12" material="shell"/>')
    a(f'{j}' + strip(f"{s}_forearm_strip", f"0 {f(sgn * 0.04)} -0.12", "0.006 0.002 0.04"))
    a(hand(s, sgn, j))
    a(f'{i}</body>')
    a(f'{ind}</body>')
    return "\n".join(p)


def upper_body(ind):
    p = []
    a = p.append
    a(f'{ind}<body name="waist" pos="0 0 0.09">')
    i = ind + "  "
    a(f'{i}<joint name="waist_z" axis="0 0 1" range="-45 45"/>')
    a(f'{i}<geom name="spine" class="col" type="box" pos="0 0 0.07" size="0.05 0.06 0.07" mass="4" material="frame"/>')
    a(f'{i}<geom name="spine_rib_l" class="vis" type="box" pos="0.01 0.07 0.07" size="0.03 0.012 0.04" material="frame"/>')
    a(f'{i}<geom name="spine_rib_r" class="vis" type="box" pos="0.01 -0.07 0.07" size="0.03 0.012 0.04" material="frame"/>')
    a(f'{i}' + drum("waist_drum", "0 0 0.005", 0.07, 0.02, "0 0 1"))
    a(f'{i}<body name="torso" pos="0 0 0.13">')
    j = i + "  "
    a(f'{j}<geom name="torso_geom" class="col" type="box" pos="-0.01 0 0.18" size="0.08 0.14 0.15" mass="12" material="frame"/>')
    a(f'{j}<geom name="chest_upper" class="vis" type="mesh" mesh="chest_upper" pos="0.008 0 0.26" material="shell"/>')
    a(f'{j}<geom name="chest_lower" class="vis" type="box" pos="0.0 0 0.12" size="0.08 0.115 0.07" material="seam"/>')
    a(f'{j}<geom name="chest_hex" class="vis" type="mesh" mesh="hex_chest" pos="0.09 0 0.115" material="shell"/>')
    a(f'{j}<geom name="chest_side_l" class="vis" type="box" pos="0.0 0.142 0.14" size="0.07 0.012 0.07" material="shell"/>')
    a(f'{j}<geom name="chest_side_r" class="vis" type="box" pos="0.0 -0.142 0.14" size="0.07 0.012 0.07" material="shell"/>')
    a(f'{j}<geom name="back_pack" class="vis" type="box" pos="-0.085 0 0.2" size="0.025 0.1 0.11" material="frame"/>')
    a(f'{j}' + strip("collar_light", "0.087 0 0.315", "0.002 0.035 0.005"))
    a(f'{j}' + strip("core_light", "0.098 0 0.172", "0.002 0.035 0.004"))
    for k, (y, z) in enumerate(((0.06, 0.2), (-0.06, 0.2), (0.13, 0.3), (-0.13, 0.3))):
        a(f'{j}<geom name="chest_bolt{k}" class="vis" type="sphere" pos="0.093 {f(y)} {f(z)}" size="0.006" material="bolt"/>')
    a(f'{j}<site name="imu" pos="0 0 0.12" size="0.015" rgba="0.1 0.6 1 1"/>')
    # head
    a(f'{j}<body name="head" pos="0 0 0.36">')
    k = j + "  "
    a(f'{k}<joint name="neck_z" axis="0 0 1" range="-70 70"/>')
    a(f'{k}<geom name="neck" class="vis" type="cylinder" pos="0 0 0.02" size="0.036 0.03" material="frame"/>')
    a(f'{k}<geom name="neck_collar" class="vis" type="box" pos="0 0 0.0" size="0.05 0.06 0.012" material="frame"/>')
    a(f'{k}<geom name="helmet" class="col" type="ellipsoid" pos="-0.005 0 0.115" size="0.085 0.075 0.1" mass="2.5" material="shell"/>')
    a(f'{k}<geom name="faceplate" class="vis" type="ellipsoid" pos="0.032 0 0.105" size="0.062 0.062 0.085" material="face"/>')
    a(f'{k}' + strip("eye_l", "0.091 0.026 0.12", "0.002 0.0045 0.024"))
    a(f'{k}' + strip("eye_r", "0.091 -0.026 0.12", "0.002 0.0045 0.024"))
    a(f'{k}' + drum("ear_l", "-0.01 0.074 0.105", 0.036, 0.012))
    a(f'{k}' + drum("ear_r", "-0.01 -0.074 0.105", 0.036, 0.012))
    a(f'{k}' + drum("ear_ring_l", "-0.01 0.088 0.105", 0.022, 0.004))
    a(f'{k}' + drum("ear_ring_r", "-0.01 -0.088 0.105", 0.022, 0.004))
    a(f'{j}</body>')
    a(arm("left", 1, j))
    a(arm("right", -1, j))
    a(f'{i}</body>')
    a(f'{ind}</body>')
    return "\n".join(p)


LEG_J = ["hip_z", "hip_x", "hip_y", "knee", "ankle_y", "ankle_x"]
ARM_J = ["shoulder_y", "shoulder_x", "shoulder_z", "elbow"]
# Actuator order is the controller's joint order: legs, waist, neck, arms, grippers.
ACTUATORS = (
    [(f"left_{j}", r) for j, r in zip(LEG_J, (100, 200, 250, 300, 160, 100))]
    + [(f"right_{j}", r) for j, r in zip(LEG_J, (100, 200, 250, 300, 160, 100))]
    + [("waist_z", 120), ("neck_z", 15)]
    + [(f"left_{j}", r) for j, r in zip(ARM_J, (60, 60, 40, 50))]
    + [(f"right_{j}", r) for j, r in zip(ARM_J, (60, 60, 40, 50))]
    + [("left_grip", 8), ("right_grip", 8)]
)


def joint_order():
    """qpos order (MJCF tree order) of the hinge joints."""
    return ([f"left_{j}" for j in LEG_J] + [f"right_{j}" for j in LEG_J] + ["waist_z", "neck_z"]
            + [f"left_{j}" for j in ARM_J] + ["left_grip"] + [f"right_{j}" for j in ARM_J] + ["right_grip"])


def stand_pose():
    q = {n: 0.0 for n in joint_order()}
    for s, sg in (("left", 1), ("right", -1)):
        q[f"{s}_hip_y"] = STAND_HIP
        q[f"{s}_knee"] = STAND_KNEE
        q[f"{s}_ankle_y"] = STAND_ANKLE
        q[f"{s}_shoulder_y"] = ARM_PITCH
        q[f"{s}_shoulder_x"] = sg * ARM_ROLL
        q[f"{s}_elbow"] = ELBOW
    # pelvis height so the soles sit on the ground: sagittal chain hip→knee→ankle
    hz = THIGH * math.cos(STAND_HIP) + SHIN * math.cos(STAND_HIP + STAND_KNEE)
    z = -HIP_Z + hz + ANKLE_H + 0.0005
    return z, q


def sensors():
    out = [
        '    <framequat name="imu_quat" objtype="site" objname="imu"/>',
        '    <gyro name="imu_gyro" site="imu"/>',
        '    <accelerometer name="imu_accel" site="imu"/>',
        '    <framepos name="pelvis_pos" objtype="body" objname="pelvis"/>',
        '    <framelinvel name="pelvis_vel" objtype="body" objname="pelvis"/>',
        '    <framequat name="left_foot_quat" objtype="body" objname="left_foot"/>',
        '    <framequat name="right_foot_quat" objtype="body" objname="right_foot"/>',
    ]
    names = [n for n, _ in ACTUATORS]
    out += [f'    <jointpos name="{n}_pos" joint="{n}"/>' for n in names]
    out += [f'    <jointvel name="{n}_vel" joint="{n}"/>' for n in names]
    out += [f'    <actuatorfrc name="{n}_trq" actuator="{n}_motor"/>' for n in names[:-2]]
    for s in ("left", "right"):
        out += [f'    <force name="{s}_foot_force" site="{s}_ankle_site"/>',
                f'    <torque name="{s}_foot_torque" site="{s}_ankle_site"/>',
                f'    <touch name="{s}_toe_touch" site="{s}_toe"/>',
                f'    <touch name="{s}_heel_touch" site="{s}_heel"/>']
    out += ['    <force name="left_hand_force" site="left_wrist_site"/>',
            '    <force name="right_hand_force" site="right_wrist_site"/>']
    return "\n".join(out)


def build():
    z, q = stand_pose()
    qpos = "0 0 %.4f 1 0 0 0  " % z + " ".join("%.4g" % q[n] for n in joint_order())
    ind = "      "
    acts = "\n".join(
        f'    <motor name="{n}_motor" joint="{n}" ctrlrange="{-r} {r}"/>' for n, r in ACTUATORS)
    return f'''<?xml version="1.0"?>
<!--
  MORTY Mk II: bipedal humanoid for Tulpa Field and .RAV IDE, rebuilt from the 2026-12
  reference render (grey shell plates, black frame and joint drums, blue light strips,
  hexagonal chest plate, black visor with two vertical eye slits).

  24 torque-controlled actuators (N·m), in controller order:
     0-5   left leg   hip_z hip_x hip_y knee ankle_y ankle_x
     6-11  right leg  (same)
     12    waist_z    13 neck_z
     14-17 left arm   shoulder_y shoulder_x shoulder_z elbow
     18-21 right arm  (same)
     22-23 left_grip, right_grip (finger curl)
  Hip yaw/roll/pitch axes meet at one point and ankle pitch/roll at another, thigh = shin =
  0.40 m: the geometry std/walker's analytic leg IK assumes. ≈ 53 kg, ≈ 1.78 m tall.
  Generated by scripts/morty_model.py; edit that and regenerate.
-->
<mujoco model="morty">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <default>
    <joint type="hinge" damping="1.5" armature="0.1" limited="true"/>
    <geom condim="3" friction="1.0 0.05 0.005" solref="0.005 1"/>
    <motor ctrllimited="true"/>
    <default class="leg">
      <!-- harmonic-drive leg actuators: reflected rotor inertia and gear friction -->
      <joint armature="0.6" damping="2.5"/>
    </default>
    <default class="col">
      <geom contype="2" conaffinity="1" group="0"/>
    </default>
    <default class="sole">
      <geom contype="2" conaffinity="1" group="0" condim="4" friction="1.2 0.06 0.002" solref="0.004 1" solimp="0.95 0.99 0.001"/>
    </default>
    <default class="vis">
      <geom contype="0" conaffinity="0" group="1" density="0"/>
    </default>
  </default>
  <visual>
    <headlight ambient="0.35 0.35 0.4" diffuse="0.6 0.6 0.6"/>
    <map znear="0.01"/>
    <quality shadowsize="4096"/>
    <global offwidth="1280" offheight="720" azimuth="150" elevation="-12"/>
  </visual>
  <asset>
{assets()}
  </asset>
  <worldbody>
    <light directional="true" diffuse="0.7 0.7 0.75" pos="0 0 6" dir="-0.3 -0.2 -1" castshadow="true"/>
    <light diffuse="0.3 0.35 0.5" pos="3 -3 4" dir="-1 1 -1"/>
    <geom name="ground" type="plane" size="40 40 0.1" material="floor" friction="1.2 0.02 0.002"/>
    <camera name="side" pos="0.3 -3.6 1.1" xyaxes="1 0 0 0 0.12 1"/>
    <camera name="front" pos="3.4 0.2 1.1" xyaxes="0 1 0 -0.12 0 1"/>
    <camera name="track" mode="trackcom" pos="1.2 -3.2 1.3" xyaxes="0.94 0.34 0 -0.06 0.17 0.98"/>
    <body name="pelvis" pos="0 0 {z:.4f}">
      <freejoint name="root"/>
      <geom name="pelvis_geom" class="col" type="box" pos="0 0 -0.03" size="0.08 0.12 0.055" mass="7" material="frame"/>
      <geom name="pelvis_plate" class="vis" type="mesh" mesh="pelvis_plate" pos="0.082 0 -0.035" material="shell"/>
      <geom name="pelvis_back" class="vis" type="box" pos="-0.075 0 -0.02" size="0.012 0.09 0.04" material="shell"/>
      <geom name="pelvis_bolt_l" class="vis" type="sphere" pos="0.095 0.04 -0.01" size="0.006" material="bolt"/>
      <geom name="pelvis_bolt_r" class="vis" type="sphere" pos="0.095 -0.04 -0.01" size="0.006" material="bolt"/>
{leg("left", 1, ind)}
{leg("right", -1, ind)}
{upper_body(ind)}
    </body>
  </worldbody>
  <contact>
    <exclude body1="pelvis" body2="left_thigh"/>
    <exclude body1="pelvis" body2="right_thigh"/>
    <exclude body1="pelvis" body2="waist"/>
    <exclude body1="torso" body2="left_upper_arm"/>
    <exclude body1="torso" body2="right_upper_arm"/>
  </contact>
  <actuator>
{acts}
  </actuator>
  <sensor>
{sensors()}
  </sensor>
  <keyframe>
    <key name="stand" qpos="{qpos}"/>
  </keyframe>
</mujoco>
'''


def main():
    OUT.write_text(build())
    print(f"wrote {OUT}")
    if "--check" in sys.argv:
        import mujoco
        m = mujoco.MjModel.from_xml_path(str(OUT))
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        print(f"nq={m.nq} nv={m.nv} nu={m.nu} nbody={m.nbody} ngeom={m.ngeom} nmesh={m.nmesh} "
              f"mass={sum(m.body_mass):.2f} kg")
        top = max(d.geom_xpos[g][2] + m.geom_rbound[g] for g in range(m.ngeom) if m.geom_bodyid[g] > 0)
        print(f"top of head ≈ {top:.2f} m, com z = {d.subtree_com[1][2]:.3f} m, ncon = {d.ncon}")


if __name__ == "__main__":
    main()
