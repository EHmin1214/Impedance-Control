import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
import pinocchio as pin
import numpy as np
import os


class JointImpedanceController(Node):
    def __init__(self):
        super().__init__('joint_impedance_controller')

        # URDF 로드
        urdf_path = os.path.join(os.getenv('HOME'), 'ros2_ws/src/simple_impedance_control/panda.urdf')
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()

        # Gains 
        self.Kp = np.array([800.0, 800.0, 800.0, 800.0, 500.0, 400.0, 300.0], dtype=float)
        # Damping(Kd)
        self.Kd = np.array([20.0, 20.0, 20.0, 20.0, 10.0, 10.0, 5.0], dtype=float)

        # home / desired
        self.q_home = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 2.571, 0.785], dtype=float)
        self.q_des = self.q_home.copy()
        self.have_target = False

        # ROS I/O
        self.pub_torque = self.create_publisher(Float64MultiArray, '/effort_controller/commands', 10)
        self.sub_joint = self.create_subscription(JointState, '/joint_states', self.joint_callback, 10)
        self.sub_qdes = self.create_subscription(Float64MultiArray, '/joint_position_target', self.qdes_callback, 10)

        self.get_logger().info("Joint Impedance Controller Started!")

    def qdes_callback(self, msg: Float64MultiArray):
        if len(msg.data) != 7:
            return
        qd = np.array(msg.data, dtype=float)
        if np.isnan(qd).any():
            return
        self.q_des = qd
        self.have_target = True

    def joint_callback(self, msg: JointState):
        if not msg.position or np.isnan(msg.position).any():
            return

        q = np.array(msg.position, dtype=float)
        dq = np.array(msg.velocity, dtype=float) if (msg.velocity and len(msg.velocity) == 7) else np.zeros_like(q)

        if len(q) != 7 or len(dq) != 7:
            return

        # target 없으면 home 유지
        if not self.have_target:
            self.q_des = self.q_home.copy()

        # gravity
        pin.computeGeneralizedGravity(self.model, self.data, q)
        g_q = self.data.g

        # impedance PD
        tau_impedance = self.Kp * (self.q_des - q) - self.Kd * dq
        tau_cmd = g_q + tau_impedance

        # clamp
        max_torque = 100.0
        tau_cmd = np.clip(tau_cmd, -max_torque, max_torque)

        out = Float64MultiArray()
        out.data = tau_cmd.tolist()
        self.pub_torque.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = JointImpedanceController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
