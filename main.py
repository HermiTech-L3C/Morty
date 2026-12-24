"""Bring-up for Kestrel or Morty: check the FPGA governor, start services, train, run ROS.

    python main.py --robot kestrel --check-fpga           # RTL vs Python governor, both robots' sizes
    python main.py --robot kestrel --train 500 --data obs.npy --save weights/kestrel
    python main.py --robot morty --service morty-motors --micropython control_interface.py --ros

Steps run in this order and only when asked for:

  --check-fpga     build the MGP governor for the robot and the original top_L demo in Icarus
                   Verilog and check their testbenches (needs iverilog)
  --service NAME   systemctl start NAME (repeatable)
  --micropython P  run a MicroPython control-interface script
  --train N        train the PINN and RL agent for N epochs on observations recorded with
                   ``python -m sim.run --record obs.npy`` (--data); needs TensorFlow
  --ros            start the ROS bridge (mother/Software_Firmware/rosnode.py); start tpu.py first

With no step flags it prints the robot's profile.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from typing import List, Optional

import numpy as np

import robots
from robots.observation import layout_for

ROOT = os.path.dirname(os.path.abspath(__file__))
FPGA = os.path.join(ROOT, "fpga")


def describe(profile) -> None:
    layout = layout_for(profile)
    print(f"{profile.title}: {profile.summary}")
    print(f"  actuators: {profile.n_actuators}  observations: {layout.dim}  "
          f"sensors: {len(profile.sensors)} ({profile.sensor_dim} values)  "
          f"stand height: {profile.stand_height:.3f} m")
    for k, v in profile.hardware_notes.items():
        print(f"  {k}: {v}")


def check_fpga(robot: str) -> bool:
    """Compile and run the governor testbench (against robots.mgp) and the top_L testbench."""
    if not shutil.which("iverilog"):
        print("iverilog not found: sudo apt-get install iverilog")
        return False
    from tools.mgp_stimulus import expected, packets, read_responses, write_stimulus
    p = robots.load(robot)
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        stim, rsp, vvp = (os.path.join(tmp, f) for f in ("stim.hex", "rsp.hex", "tb.vvp"))
        pk = packets(robot)
        write_stimulus(stim, pk)
        src = [os.path.join(FPGA, f) for f in ("uart_rx.v", "uart_tx.v", "governor.v",
                                               f"governor_{robot}.v", "sim/governor_tb.v")]
        subprocess.run(["iverilog", "-g2012", f"-DROBOT=governor_{robot}",
                        f"-DN_JOINTS={p.n_actuators}", "-o", vvp] + src, check=True)
        subprocess.run(["vvp", "-n", vvp, f"+stim={stim}", f"+out={rsp}"], check=True,
                       stdout=subprocess.DEVNULL)
        got, want = read_responses(rsp), expected(robot, pk)
        match = got == want
        print(f"governor_{robot}: {len(pk)} packets, RTL {'matches' if match else 'DIFFERS FROM'} "
              f"the Python model")
        ok &= match

        top = [os.path.join(FPGA, f) for f in ("uart_rx.v", "uart_tx.v", "uart_comm.v", "cpu.v",
                                               "fpga.v", "top_L.v", "sim/testbench.v")]
        subprocess.run(["iverilog", "-g2012", "-o", vvp] + top, check=True)
        out = subprocess.run(["vvp", "-n", vvp], check=True, capture_output=True, text=True).stdout
        passed = "PASS" in out
        print(f"top_L demo: {'PASS' if passed else 'FAIL'}")
        ok &= passed
    return ok


def start_systemd_service(name: str) -> None:
    try:
        subprocess.run(["systemctl", "start", name], check=True)
        print(f"started {name}")
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"could not start {name}: {e}")


def run_micropython(path: str) -> None:
    try:
        subprocess.run(["micropython", path], check=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"MicroPython script {path} failed: {e}")


def train(robot: str, epochs: int, data: Optional[str], save: Optional[str]) -> None:
    import tpu
    tpu._require_tf()
    p = robots.load(robot)
    layout = layout_for(p)
    if data:
        x = np.load(data).astype(np.float32)
        if x.shape[1] != layout.dim:
            raise SystemExit(f"{data} has {x.shape[1]} features; {p.title} needs {layout.dim}")
    else:
        print("no --data: training on random observations (record real ones with sim/run.py --record)")
        x = np.random.default_rng(0).normal(0, 0.3, (256, layout.dim)).astype(np.float32)
    pinn, dreamer, agent, opt_p, opt_r = tpu.build_models(p, layout.dim)
    tpu.train(pinn, agent, opt_p, opt_r, x, num_epochs=epochs)
    if save:
        os.makedirs(os.path.dirname(save) or ".", exist_ok=True)
        for name, mdl in (("pinn", pinn), ("dreamer", dreamer), ("agent", agent)):
            mdl(x[:1])                                  # make sure every layer is built
            mdl.save_weights(f"{save}.{name}.weights.h5")
        print(f"saved weights to {save}.*.weights.h5")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default=robots.DEFAULT_ROBOT, choices=robots.available())
    ap.add_argument("--check-fpga", action="store_true")
    ap.add_argument("--service", action="append", default=[])
    ap.add_argument("--micropython", metavar="SCRIPT")
    ap.add_argument("--train", type=int, metavar="EPOCHS", default=0)
    ap.add_argument("--data", help="observations from sim/run.py --record")
    ap.add_argument("--save", help="weights prefix, e.g. weights/kestrel")
    ap.add_argument("--ros", action="store_true")
    a = ap.parse_args(argv)

    profile = robots.load(a.robot)
    describe(profile)
    ok = True
    if a.check_fpga:
        ok = check_fpga(a.robot)
    for name in a.service:
        start_systemd_service(name)
    if a.micropython:
        run_micropython(a.micropython)
    if a.train:
        train(a.robot, a.train, a.data, a.save)
    if a.ros:
        sys.argv = [sys.argv[0], f"_robot:={a.robot}"]
        from mother.Software_Firmware.rosnode import main as ros_main
        ros_main()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
