# Morty (archived)

Morty was HermiTech's first biped and the robot this repository is named for: 16 body joints
and two gripper slides, 54.2 kg in the compiled model, run by an i.MX 8M Mini + Zynq UltraScale+
mainboard that fit in a cookie tin. Kestrel has replaced him in .RAV IDE, Tulpa Field and the
control stack at the top of this repository. Everything here is kept as it was when he retired
(Dec 25, 2026) and is no longer tested.

<p align="center">
  <img src="images/Mort.jpg" alt="Morty" width="360">
</p>

| Path | What it is |
|---|---|
| `models/morty.xml` | Morty's MuJoCo model, as used by .RAV IDE, Tulpa Field and Tulpa-vane |
| `models/morty-mk2.xml` | The Mk2 variant from Tulpa Field's custom-robot example |
| `mother/` | The mainboard: `skidl` netlist (`mortymb.py`), BOM, power budget, decoupling, OS and boot plans ([readme](mother/readme.md)) |
| `fpga/governor_morty.v` | The MGP governor wrapper generated for his 18 actuators |
| `ravide-project/` | His .RAV IDE workspace (Tulpa controllers, FPGA protocol port, VCD and walking demos) |
| `tulpa-field-project/` | His Tulpa Field example project |
| `scripts/morty_model.py` | The script that built his model for Tulpa Field |
| `images/` | Photos and renders: Morty, the mainboard in its tin, and Kestrel beside him |

The two app projects point at `../models/`, so they open from this folder in .RAV IDE or Tulpa
Field. The control stack's tests still read `models/morty.xml` once, to check that Kestrel keeps
his joint names and that his limit table matches its Tulpa port.

<p align="center">
  <img src="images/kestrel-and-morty.png" alt="Kestrel (left) and Morty (right) in their standing pose" width="560">
</p>
