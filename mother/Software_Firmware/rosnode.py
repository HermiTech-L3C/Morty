"""ROS bridge between the robot and the TPU control server (tpu.py), for Kestrel or Morty.

Subscribes to the robot's sensor topics, assembles the observation vector the TPU models were
trained on (robots/observation.py), sends it to tpu.py as a checked frame and publishes the
torques that come back after the FPGA governor:

    rosrun bipedal_control rosnode.py _robot:=kestrel _tpu_host:=127.0.0.1 _tpu_port:=5000

Subscribed                                   Published
  /joint_states        sensor_msgs/JointState    /control_signals  std_msgs/Float64MultiArray
  /hand_joint_states   sensor_msgs/JointState                      (torques, N*m, actuator order)
  /imu                 sensor_msgs/Imu           /joint_commands   sensor_msgs/JointState
  /left_foot_force     geometry_msgs/Wrench                        (the same torques, by name)
  /right_foot_force    geometry_msgs/Wrench
  /foot_force          geometry_msgs/Wrench     (total load, split evenly; the first Morty topic)
  /object_force        geometry_msgs/Wrench     (right wrist force)
  /cp_margin           std_msgs/Float64         (capture-point margin from the state estimator)

Joint states are matched by name, so the order the drivers publish in doesn't matter. The
first version normalised each input with a StandardScaler refit on its own last 100 samples,
so the same pose gave different inputs from one second to the next; the observation layout is
now fixed and the same in simulation (sim/run.py --record) and on the robot.

Nothing runs at import: ``main()`` starts the node.
"""

from __future__ import annotations

import math
import os
import socket
import sys
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import robots  # noqa: E402
from robots.link import KIND_HELLO, KIND_OBS, KIND_TORQUE, recv_frame, send_frame  # noqa: E402
from robots.observation import RobotState, layout_for  # noqa: E402


def quat_to_roll_pitch(x: float, y: float, z: float, w: float):
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    return roll, pitch


class StateAssembler:
    """Collects the latest reading of every sensor and builds observation vectors.

    Pure Python (no rospy), so it is tested without ROS: feed it with plain values or with
    messages that have the same fields.
    """

    def __init__(self, profile, mass: Optional[float] = None):
        self.profile = profile
        self.layout = layout_for(profile, mass)
        self.index = {a.joint: i for i, a in enumerate(profile.actuators)}
        n = profile.n_actuators
        self.q: List[Optional[float]] = [None] * n
        self.dq = [0.0] * n
        self.tau = [0.0] * n
        self.foot = [0.0, 0.0]
        self.hand_force = [0.0, 0.0, 0.0]
        self.roll = self.pitch = 0.0
        self.gyro = [0.0, 0.0, 0.0]
        self.margin = 0.0

    def update_joints(self, names: Sequence[str], position: Sequence[float],
                      velocity: Sequence[float] = (), effort: Sequence[float] = ()) -> int:
        """Store readings for the joints this robot has; returns how many matched."""
        matched = 0
        for k, name in enumerate(names):
            i = self.index.get(name)
            if i is None:
                continue
            matched += 1
            self.q[i] = float(position[k])
            if k < len(velocity):
                self.dq[i] = float(velocity[k])
            if k < len(effort):
                self.tau[i] = float(effort[k])
        return matched

    def update_imu(self, orientation_xyzw: Sequence[float], gyro: Sequence[float]) -> None:
        self.roll, self.pitch = quat_to_roll_pitch(*orientation_xyzw)
        self.gyro = [float(g) for g in gyro[:3]]

    def missing(self) -> List[str]:
        return [a.joint for a, v in zip(self.profile.actuators, self.q) if v is None]

    def ready(self) -> bool:
        return not self.missing()

    def observation(self) -> List[float]:
        if not self.ready():
            raise RuntimeError(f"no reading yet for {', '.join(self.missing())}")
        return self.layout.pack(RobotState(
            q=self.q, dq=self.dq, tau=self.tau, foot_force=self.foot, hand_force=self.hand_force,
            roll=self.roll, pitch=self.pitch, gyro=self.gyro, margin=self.margin))


class RosBridge:
    def __init__(self, robot: str, tpu_host: str = "127.0.0.1", tpu_port: int = 5000):
        import rospy
        from sensor_msgs.msg import Imu, JointState
        from geometry_msgs.msg import Wrench
        from std_msgs.msg import Float64, Float64MultiArray

        self.rospy = rospy
        self.profile = robots.load(robot)
        self.state = StateAssembler(self.profile)
        self.JointState, self.Float64MultiArray = JointState, Float64MultiArray
        self.control_pub = rospy.Publisher("/control_signals", Float64MultiArray, queue_size=10)
        self.command_pub = rospy.Publisher("/joint_commands", JointState, queue_size=10)
        self.sock = self._connect(tpu_host, tpu_port)

        rospy.Subscriber("/joint_states", JointState, self._on_joints)
        rospy.Subscriber("/hand_joint_states", JointState, self._on_hand_joints)
        rospy.Subscriber("/imu", Imu, self._on_imu)
        rospy.Subscriber("/left_foot_force", Wrench, lambda m: self._on_foot(0, m))
        rospy.Subscriber("/right_foot_force", Wrench, lambda m: self._on_foot(1, m))
        rospy.Subscriber("/foot_force", Wrench, self._on_total_foot)
        rospy.Subscriber("/object_force", Wrench, self._on_object_force)
        rospy.Subscriber("/cp_margin", Float64, self._on_margin)
        rospy.loginfo("%s bridge: %d actuators, %d observations, TPU at %s:%d",
                      self.profile.title, self.profile.n_actuators, self.state.layout.dim,
                      tpu_host, tpu_port)

    def _connect(self, host: str, port: int) -> Optional[socket.socket]:
        try:
            s = socket.create_connection((host, port), timeout=5.0)
            send_frame(s, KIND_HELLO, [self.profile.n_actuators, self.state.layout.dim])
            return s
        except OSError as e:
            self.rospy.logerr("cannot reach the TPU server at %s:%d: %s", host, port, e)
            return None

    # -------------------------------------------------------------- callbacks
    def _on_joints(self, msg) -> None:
        self.state.update_joints(msg.name, msg.position, msg.velocity, msg.effort)
        self.tick()

    def _on_hand_joints(self, msg) -> None:
        self.state.update_joints(msg.name, msg.position, msg.velocity, msg.effort)

    def _on_imu(self, msg) -> None:
        o, w = msg.orientation, msg.angular_velocity
        self.state.update_imu((o.x, o.y, o.z, o.w), (w.x, w.y, w.z))

    def _on_foot(self, side: int, msg) -> None:
        self.state.foot[side] = max(0.0, msg.force.z)

    def _on_total_foot(self, msg) -> None:
        self.state.foot = [max(0.0, msg.force.z) / 2] * 2

    def _on_object_force(self, msg) -> None:
        self.state.hand_force = [msg.force.x, msg.force.y, msg.force.z]

    def _on_margin(self, msg) -> None:
        self.state.margin = msg.data

    # -------------------------------------------------------------- control tick
    def tick(self) -> None:
        if self.sock is None:
            return
        if not self.state.ready():
            self.rospy.logdebug_throttle(5.0, "waiting for joints: %s" % self.state.missing())
            return
        try:
            send_frame(self.sock, KIND_OBS, self.state.observation())
            _, torques = recv_frame(self.sock, KIND_TORQUE, self.profile.n_actuators)
        except (OSError, ValueError, ConnectionError) as e:
            self.rospy.logerr("TPU link failed: %s", e)
            self.sock = None
            return
        self.publish(torques)

    def publish(self, torques: Sequence[float]) -> None:
        self.control_pub.publish(self.Float64MultiArray(data=list(torques)))
        cmd = self.JointState()
        cmd.header.stamp = self.rospy.Time.now()
        cmd.name = self.profile.joint_names
        cmd.effort = list(torques)
        self.command_pub.publish(cmd)


def main() -> None:
    import rospy
    rospy.init_node("bipedal_humanoid_control", anonymous=True)
    RosBridge(rospy.get_param("~robot", robots.DEFAULT_ROBOT),
              rospy.get_param("~tpu_host", "127.0.0.1"),
              int(rospy.get_param("~tpu_port", 5000)))
    rospy.spin()


if __name__ == "__main__":
    main()
