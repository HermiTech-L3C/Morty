# FPGA Component Modules

Verilog for the FPGA side of the control stack, for Kestrel: the MGP torque governor that every
motor command passes through, an 8N1 UART, and the original CPU → UART → FPGA demo from Morty,
the first robot.

___
![FPGAdiagram](../docs/images/fpga/fpga-diagram.jpeg)

For FPGA design and development, see AMD's [Vivado and Vitis design suites](https://www.xilinx.com/products/design-tools.html), which cover design, simulation and implementation for Xilinx FPGAs (Morty's archived mainboard carried a Zynq UltraScale+).
___

## Torque governor

```
uart_rx ─► packet parser ─► clamp + slew limit (one joint per clock) ─► response ─► uart_tx
                                    │
                       watchdog ────┘  zero torque if good commands stop for WD_LIMIT clocks
```

| File | What it is |
|---|---|
| `governor.v` | The governor core, sized by `N` and per-joint `LIMIT_LO` / `LIMIT_HI` / `SLEW` parameters |
| `governor_kestrel.v` | Generated wrapper for Kestrel: 44 actuators, 91-byte commands |
| `uart_rx.v`, `uart_tx.v` | 8N1 UART: two-flop synchroniser, mid-bit sampling, glitch rejection |
| `sim/governor_tb.v` | Plays MGP packets from a file and records the responses |

The wrapper is generated from the model: `python -m tools.gen_fpga_limits` (and
`--check` to see whether they are current). It lists its joints and limits at the top. Morty's wrapper is archived in
`archive/morty/fpga/`.

### MGP packets

```
command  (2N+3 bytes): 0xA5 | seq | N x int16 LE torque [0.01 N·m] | crc8(seq..data)
response (2N+4 bytes): 0x5A | seq | N x int16 LE governed torque  | flags | crc8(seq..flags)
flags: bit0 CRC error, bit1 torque clamped, bit2 slew limited, bit3 watchdog tripped
```

CRC-8 uses polynomial 0x07 with initial value 0. For Kestrel (N = 44) these are 91- and 92-byte
packets; Morty's (N = 18) were the 39- and 40-byte packets of his Tulpa port in .RAV IDE. For each joint the governor clamps the request to
`[LIMIT_LO, LIMIT_HI]`, then limits the change from the last governed value to `SLEW` (one full
limit, so a full-scale reversal takes two packets). A packet with a bad CRC changes nothing and is
answered with the CRC flag. After `WD_LIMIT` clocks without a good packet every output goes to
zero and the next response carries the watchdog flag. The governed torques are also available
in parallel on `torque` (joint 0 in the low 16 bits) with a `torque_update` strobe, for a motor
stage on the same chip.

Defaults: 100 MHz clock, 1 Mbaud (`DIV = 100`), 50 ms watchdog (`WD_LIMIT = 5000000`). The host
(`robots/link.py`) waits for each response before sending the next command; bytes that arrive
while the governor is still answering are dropped.

`robots/mgp.py` holds a bit-exact Python model of the same datapath, which the simulator and
the software fallback use, and which the tests compare against this RTL.

## Original demo modules

| File | Module | What it does |
|---|---|---|
| `cpu.v` | `cpu_module` | Counter that streams its value out, with an overflow flag |
| `fpga.v` | `fpga_module` | Adds a constant to its input, with overflow and parity flags |
| `uart_comm.v` | `uart_comm` | UART between them (9600 baud at 100 MHz) |
| `top_L.v` | `top_level` | Wires CPU → UART → FPGA and packs every error flag into `debug_data_out` |
| `sim/testbench.v` | `testbench` | Sends three bytes and checks that each one arrives intact |
| `const/constraints.xdc` | | Pin placeholders (`PIOA`..`PIOD`); set these to the board's pins |

`uart_comm.v` now runs on `uart_rx.v` and `uart_tx.v` with the same ports. The first version
shared one baud counter between receive and transmit, sampled each bit at its edge instead of its
middle, wrote nine bits into an eight-bit buffer and stopped transmitting after its first byte;
run against the new testbench it delivered every byte one late. `error_flags[0]` is now a sticky
framing-error flag and `error_flags[1]` is reserved.

## Running the testbenches

```sh
python main.py --check-fpga                   # both testbenches, responses checked against Python
python -m pytest tests/test_fpga.py           # the same, plus a Yosys synthesis check
```

or by hand:

```sh
python -m tools.mgp_stimulus --robot kestrel --out /tmp/stim.hex --expect /tmp/expect.hex
iverilog -g2012 -DROBOT=governor_kestrel -DN_JOINTS=44 -o /tmp/tb.vvp \
    fpga/uart_rx.v fpga/uart_tx.v fpga/governor.v fpga/governor_kestrel.v fpga/sim/governor_tb.v
vvp -n /tmp/tb.vvp +stim=/tmp/stim.hex +out=/tmp/rsp.hex && cmp /tmp/rsp.hex /tmp/expect.hex

iverilog -g2012 -o /tmp/top.vvp fpga/uart_rx.v fpga/uart_tx.v fpga/uart_comm.v \
    fpga/cpu.v fpga/fpga.v fpga/top_L.v fpga/sim/testbench.v && vvp -n /tmp/top.vvp
```

For production-grade FPGA work, professional design services such as [Fidus](https://fidus.com/)
can help take these modules to a finished board.
