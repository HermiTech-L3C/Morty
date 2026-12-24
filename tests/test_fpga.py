import os
import shutil
import subprocess

import pytest

import robots
from tools import gen_fpga_limits
from tools.mgp_stimulus import expected, packets, read_responses, write_stimulus

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FPGA = os.path.join(ROOT, "fpga")
needs_iverilog = pytest.mark.skipif(not shutil.which("iverilog"), reason="needs Icarus Verilog")


def test_generated_governors_are_up_to_date():
    assert gen_fpga_limits.main(["--check"]) == 0


@needs_iverilog
@pytest.mark.parametrize("name", ["kestrel", "morty"])
def test_governor_rtl_matches_python_model(name, tmp_path):
    n = robots.load(name).n_actuators
    stim, rsp, vvp = tmp_path / "stim.hex", tmp_path / "rsp.hex", tmp_path / "tb.vvp"
    pk = packets(name)
    write_stimulus(str(stim), pk)
    src = [os.path.join(FPGA, f) for f in ("uart_rx.v", "uart_tx.v", "governor.v",
                                           f"governor_{name}.v", "sim/governor_tb.v")]
    subprocess.run(["iverilog", "-g2012", f"-DROBOT=governor_{name}", f"-DN_JOINTS={n}",
                    "-o", str(vvp)] + src, check=True)
    out = subprocess.run(["vvp", "-n", str(vvp), f"+stim={stim}", f"+out={rsp}"],
                         check=True, capture_output=True, text=True).stdout
    assert "FAIL" not in out
    assert read_responses(str(rsp)) == expected(name, pk)


@needs_iverilog
def test_top_level_demo_receives_bytes(tmp_path):
    vvp = tmp_path / "top.vvp"
    src = [os.path.join(FPGA, f) for f in ("uart_rx.v", "uart_tx.v", "uart_comm.v", "cpu.v",
                                           "fpga.v", "top_L.v", "sim/testbench.v")]
    subprocess.run(["iverilog", "-g2012", "-o", str(vvp)] + src, check=True)
    out = subprocess.run(["vvp", "-n", str(vvp)], check=True, capture_output=True, text=True).stdout
    assert "PASS" in out and "FAIL" not in out


@pytest.mark.skipif(not shutil.which("yosys"), reason="needs Yosys")
@pytest.mark.parametrize("top,files", [
    ("governor_morty", ["uart_rx.v", "uart_tx.v", "governor.v", "governor_morty.v"]),
    ("governor_kestrel", ["uart_rx.v", "uart_tx.v", "governor.v", "governor_kestrel.v"]),
    ("top_level", ["uart_rx.v", "uart_tx.v", "uart_comm.v", "cpu.v", "fpga.v", "top_L.v"]),
])
def test_rtl_synthesises(top, files):
    script = f"read_verilog {' '.join(files)}; synth -top {top} -flatten"
    out = subprocess.run(["yosys", "-q", "-p", script], cwd=FPGA, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
