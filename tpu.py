"""TPU-side control server for Kestrel and Morty.

Receives observation frames from the ROS node, turns them into joint torques and sends back
what the FPGA torque governor lets through:

    observation -> Dreamer goals -> CasADi refinement (or the RL actor) -> torques
                -> MGP packet -> FPGA governor (clamp, slew, watchdog) -> ROS node

Every width comes from the robot profile (robots/), so one script serves both robots:

    python tpu.py --robot kestrel                   # 118 observations in, 44 torques out
    python tpu.py --robot morty --fpga /dev/ttyUSB0 # 60 in, 18 out, real FPGA governor

Without --fpga the bit-exact software governor (robots.mgp.GovernorModel) does the clamping.
The learning models need TensorFlow; the server, optimiser and governor link do not.
"""

from __future__ import annotations

import argparse
import logging
import os
import socket
from functools import lru_cache
from typing import Optional, Sequence

import numpy as np

import robots
from robots.link import (KIND_HELLO, KIND_OBS, KIND_TORQUE, GovernorLink, recv_frame,
                         send_frame)
from robots.observation import layout_for

log = logging.getLogger("tpu")

try:  # TensorFlow is only needed for the learning models
    import tensorflow as tf
    from tensorflow.keras import layers, models, optimizers
except ImportError:  # pragma: no cover - depends on the machine
    tf = None

# PYNQ (FPGA DMA offload of the PINN's middle layer) is optional too, and is only touched
# when a model asks for it, never at import.
_dma = None


def _fpga_dma():
    """The bitstream's AXI DMA, loaded once from $MORTY_BITSTREAM; None when unavailable."""
    global _dma
    if _dma is None:
        path = os.environ.get("MORTY_BITSTREAM")
        if not path:
            return None
        try:
            from pynq import Overlay
            _dma = Overlay(path).axi_dma_0
        except Exception as e:  # noqa: BLE001 - no board, no bitstream, no PYNQ
            log.warning("FPGA overlay unavailable (%s); running the PINN on the CPU", e)
            _dma = False
    return _dma or None


# ------------------------------------------------------------------ learning models
if tf is not None:

    class BipedalHumanoidPINN(models.Model):
        """Physics-informed network: observation (obs_dim) -> normalised torques (n_actuators)."""

        def __init__(self, obs_dim: int, act_dim: int, use_fpga: bool = False):
            super().__init__()
            self.obs_dim, self.act_dim = obs_dim, act_dim
            self.fc1 = layers.Dense(512, activation="relu")
            self.fc2 = layers.Dense(512, activation="relu")
            self.fc3 = layers.Dense(256, activation="relu")
            self.fc4 = layers.Dense(act_dim, activation="tanh")
            self.dropout = layers.Dropout(0.4)
            self.use_fpga = use_fpga and _fpga_dma() is not None

        def call(self, inputs, training=False):
            x = self.fc1(inputs)
            x = self.fc2(x)
            if training:
                x = self.dropout(x)
            x = self.fc3(x)
            if self.use_fpga and not training:
                x = self.offload_to_fpga(x)
            return self.fc4(x)

        def offload_to_fpga(self, data):
            from pynq import allocate
            dma = _fpga_dma()
            data_np = data.numpy() if hasattr(data, "numpy") else np.array(data)
            inp = allocate(shape=data_np.shape, dtype=np.float32)
            out = allocate(shape=data_np.shape, dtype=np.float32)
            np.copyto(inp, data_np.astype(np.float32))
            dma.sendchannel.transfer(inp)
            dma.recvchannel.transfer(out)
            dma.sendchannel.wait()
            dma.recvchannel.wait()
            return tf.constant(np.copy(out), dtype=tf.float32)

    class DreamerModel(models.Model):
        """Recurrent world model: observation (or a short history) -> high-level goals."""

        def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
            super().__init__()
            self.gru = layers.GRU(hidden_dim, return_sequences=False)
            self.fc_goal = layers.Dense(act_dim, activation="tanh")

        def call(self, inputs, training=False):
            if len(inputs.shape) == 2:          # (batch, obs) -> (batch, 1, obs)
                inputs = tf.expand_dims(inputs, axis=1)
            return self.fc_goal(self.gru(inputs, training=training))

    class RLAgent(models.Model):
        """Actor-critic agent; the actor sees the observation and Dreamer's goals side by side.

        The first version added goals to the state, which only worked while both were 60 wide;
        Kestrel's 118 observations drive 44 actuators, so the two are concatenated instead.
        The critic is Q(s, a), so the actor's loss reaches the actor's weights.
        """

        def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256,
                     dreamer_model=None, goal_blend_weight: float = 0.1):
            super().__init__()
            self.dreamer_model = dreamer_model
            self.goal_blend_weight = goal_blend_weight
            self.obs_dim, self.act_dim = obs_dim, act_dim
            self.hidden_dim = hidden_dim
            self.actor_fc1 = layers.Dense(hidden_dim, activation="relu")
            self.actor_fc2 = layers.Dense(act_dim, activation="tanh")
            self.critic_fc1 = layers.Dense(hidden_dim, activation="relu")
            self.critic_fc2 = layers.Dense(1)

        def build(self, input_shape=None):
            width = self.obs_dim + self.act_dim
            for layer, shape in ((self.actor_fc1, width), (self.actor_fc2, self.hidden_dim),
                                 (self.critic_fc1, width), (self.critic_fc2, self.hidden_dim)):
                if not layer.built:
                    layer.build((None, shape))
            super().build(input_shape)

        def actor(self, state, training=False):
            if self.dreamer_model is not None:
                goals = self.dreamer_model(state, training=training)
            else:
                goals = tf.zeros((tf.shape(state)[0], self.act_dim), dtype=state.dtype)
            x = tf.concat([state, self.goal_blend_weight * goals], axis=-1)
            return self.actor_fc2(self.actor_fc1(x))

        def critic(self, state, action, training=False):
            return self.critic_fc2(self.critic_fc1(tf.concat([state, action], axis=-1)))

        def call(self, inputs, training=False):
            return self.actor(inputs, training=training)

    def physics_informed_loss(pinn_model, inputs, targets=None, effort_weight=0.1,
                              smoothness_weight=0.01, balance_weight=0.1):
        """Data loss plus control effort, input-smoothness and zero-net-torque penalties."""
        inputs = tf.convert_to_tensor(inputs, dtype=tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(inputs)
            predictions = pinn_model(inputs, training=True)
        grads = tape.gradient(predictions, inputs)
        if targets is not None:
            data_loss = tf.reduce_mean(tf.square(predictions - targets))
        else:
            data_loss = tf.constant(0.0)
        effort_loss = tf.reduce_mean(tf.square(predictions))
        smoothness_loss = tf.reduce_mean(tf.square(grads)) if grads is not None else 0.0
        balance_loss = tf.square(tf.reduce_mean(predictions))
        return (data_loss + effort_weight * effort_loss + smoothness_weight * smoothness_loss
                + balance_weight * balance_loss)

    def stability_reward(obs, action):
        """One-step reward from the observation's tail (roll, pitch, gyro x/y, 10 x margin)."""
        roll, pitch, margin = obs[:, -5], obs[:, -4], obs[:, -1]
        return (0.1 * margin - (tf.square(roll) + tf.square(pitch))
                - 0.01 * tf.reduce_mean(tf.square(action), axis=-1))

    def train(pinn_model, rl_agent, optimizer_pinn, optimizer_rl, inputs, num_epochs=1000,
              targets=None, log_every=100):
        """Train the PINN and the RL agent on recorded observations (sim/run.py --record)."""
        x = tf.constant(inputs, dtype=tf.float32)
        y = None if targets is None else tf.constant(targets, dtype=tf.float32)
        history = []
        for epoch in range(num_epochs):
            with tf.GradientTape() as tape_pinn:
                pinn_loss = physics_informed_loss(pinn_model, x, y)
            g = tape_pinn.gradient(pinn_loss, pinn_model.trainable_variables)
            optimizer_pinn.apply_gradients(
                [(gi, v) for gi, v in zip(g, pinn_model.trainable_variables) if gi is not None])

            with tf.GradientTape() as tape_rl:
                actions = rl_agent.actor(x, training=True)
                r = stability_reward(x, actions)
                q_taken = tf.squeeze(rl_agent.critic(x, tf.stop_gradient(actions)), -1)
                critic_loss = tf.reduce_mean(tf.square(q_taken - tf.stop_gradient(r)))
                actor_loss = -tf.reduce_mean(rl_agent.critic(x, actions))
                rl_loss = actor_loss + 0.5 * critic_loss
            g = tape_rl.gradient(rl_loss, rl_agent.trainable_variables)
            optimizer_rl.apply_gradients(
                [(gi, v) for gi, v in zip(g, rl_agent.trainable_variables) if gi is not None])
            history.append((float(pinn_loss), float(rl_loss)))
            if log_every and epoch % log_every == 0:
                print(f"Epoch {epoch:4d}: PINN loss = {float(pinn_loss):.4f}, RL loss = {float(rl_loss):.4f}")
        return history

    def build_models(profile, obs_dim: int, use_fpga: bool = False):
        n = profile.n_actuators
        pinn = BipedalHumanoidPINN(obs_dim, n, use_fpga=use_fpga)
        dreamer = DreamerModel(obs_dim, n)
        agent = RLAgent(obs_dim, n, dreamer_model=dreamer)
        return pinn, dreamer, agent, optimizers.Adam(1e-3), optimizers.Adam(1e-3)


def _require_tf() -> None:
    if tf is None:
        raise SystemExit("TensorFlow is not installed: pip install tensorflow")


# ------------------------------------------------------------------ CasADi refinement
@lru_cache(maxsize=None)
def define_optimization_problem(n_controls: int, goal_weight: float = 0.1):
    """min u'u + w |u - g|^2, -1 <= u <= 1, with Dreamer's goals g as a parameter.

    Built once per width and reused every tick (the first version rebuilt IPOPT each call).
    """
    import casadi as ca
    u = ca.MX.sym("u", n_controls)
    g = ca.MX.sym("g", n_controls)
    objective = ca.dot(u, u) + goal_weight * ca.sumsqr(u - g)
    nlp = {"x": u, "p": g, "f": objective}
    opts = {"ipopt.print_level": 0, "print_time": 0, "ipopt.sb": "yes"}
    solver = ca.nlpsol("solver", "ipopt", nlp, opts)
    return solver, -np.ones(n_controls), np.ones(n_controls)


def refine(goals: Sequence[float], goal_weight: float = 0.1) -> np.ndarray:
    """Normalised controls from Dreamer's goals; closed form if CasADi isn't installed."""
    g = np.asarray(goals, dtype=float).reshape(-1)
    try:
        solver, lb, ub = define_optimization_problem(len(g), goal_weight)
    except ImportError:
        return np.clip(goal_weight * g / (1.0 + goal_weight), -1.0, 1.0)
    sol = solver(x0=np.clip(g, -1, 1), p=g, lbx=lb, ubx=ub)
    return np.asarray(sol["x"].full()).reshape(-1)


def optimize_with_casadi(dreamer_model, inputs) -> np.ndarray:
    goals = dreamer_model(inputs)
    goals = goals.numpy() if hasattr(goals, "numpy") else np.asarray(goals)
    return refine(goals.reshape(-1))


# ------------------------------------------------------------------ server
class ControlServer:
    def __init__(self, robot: str, fpga_port: Optional[str] = None, baud: int = 1_000_000,
                 policy: str = "dreamer", weights: Optional[str] = None):
        self.profile = robots.load(robot)
        self.layout = layout_for(self.profile)
        self.governor = GovernorLink(self.profile, fpga_port, baud)
        self.policy = policy
        _require_tf()
        self.pinn, self.dreamer, self.agent, _, _ = build_models(self.profile, self.layout.dim)
        if weights:
            for name, mdl in (("pinn", self.pinn), ("dreamer", self.dreamer), ("agent", self.agent)):
                mdl(tf.zeros((1, self.layout.dim)))
                mdl.load_weights(f"{weights}.{name}.weights.h5")

    def step(self, obs: Sequence[float]) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        if self.policy == "rl":
            u = self.agent(x).numpy().reshape(-1)
        elif self.policy == "pinn":
            u = self.pinn(x).numpy().reshape(-1)
        else:
            u = optimize_with_casadi(self.dreamer, x)
        torques, _ = self.governor.exchange(self.profile.denormalize(u))
        return np.asarray(torques, dtype=np.float32)

    def serve(self, host: str = "0.0.0.0", port: int = 5000) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(1)
        log.info("%s control server on %s:%d (%d observations -> %d torques, governor: %s)",
                 self.profile.title, host, port, self.layout.dim, self.profile.n_actuators,
                 self.governor.backend)
        conn, addr = srv.accept()
        log.info("ROS node connected from %s", addr)
        with conn:
            _, hello = recv_frame(conn, KIND_HELLO, 2)
            if [int(v) for v in hello] != [self.profile.n_actuators, self.layout.dim]:
                raise SystemExit(f"ROS node is configured for a different robot: {hello}")
            while True:
                try:
                    _, obs = recv_frame(conn, KIND_OBS, self.layout.dim)
                except ConnectionError:
                    break
                send_frame(conn, KIND_TORQUE, self.step(obs))
        log.info("governor: %s", self.governor.stats())
        self.governor.close()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default=robots.DEFAULT_ROBOT, choices=robots.available())
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--fpga", metavar="SERIAL_PORT", help="FPGA governor UART, e.g. /dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=1_000_000)
    ap.add_argument("--policy", choices=["dreamer", "rl", "pinn"], default="dreamer")
    ap.add_argument("--weights", help="prefix of weights saved by main.py --train")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    ControlServer(a.robot, a.fpga, a.baud, a.policy, a.weights).serve(a.host, a.port)


if __name__ == "__main__":
    main()
