import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker
import pinocchio as pin
import numpy as np
import time
import os
import math

class PandaSimulator(Node):
    def __init__(self):
        super().__init__('panda_simulator')

        # 1) URDF 로드
        pkg_path = os.path.join(os.getenv('HOME'), 'ros2_ws/src/simple_impedance_control')
        urdf_path = os.path.join(pkg_path, 'panda.urdf')
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()

        # 2) 로봇 상태 초기화
        self.q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], dtype=float)
        self.dq = np.zeros(self.model.nv, dtype=float)
        self.tau_input = np.zeros(self.model.nv, dtype=float)

        # 3) 통신 설정
        self.create_subscription(Float64MultiArray, '/effort_controller/commands', self.torque_callback, 10)
        self.pub_joint = self.create_publisher(JointState, '/joint_states', 10)
        self.pub_object = self.create_publisher(PoseStamped, '/object_pose', 10)
        self.pub_marker = self.create_publisher(Marker, '/object_marker', 10)

        # 4) 물리 연산 (1000Hz)
        self.dt = 0.001
        self.timer = self.create_timer(self.dt, self.physics_loop)
        
        self.world_frame = "base"
        self.joint_names = [f'fer_joint{i+1}' for i in range(7)]

        # --- [수정] 물체 이동 관련 변수 ---
        self.center_pos = np.array([0.6, 0.0, 0.60])  # 이동 중심점
        self.move_radius = 0.30      # 이동 반경 (15cm)
        self.move_period = 50.0      # 이동 주기 (20초) - 천천히 움직임
        self.start_time = time.time()

        # Marker Property
        self.marker_diameter = 0.08
        self.get_logger().info("Simulator Started! Object will move continuously.")

    def torque_callback(self, msg: Float64MultiArray):
        if len(msg.data) == 7 and not np.isnan(msg.data).any():
            self.tau_input = np.array(msg.data, dtype=float)

    def physics_loop(self):
        # 1. Dynamics
        M = pin.crba(self.model, self.data, self.q)
        M += np.eye(self.model.nv) * 0.05
        h = pin.rnea(self.model, self.data, self.q, self.dq, np.zeros(self.model.nv))
        damping = 0.5 * self.dq  # Damping을 좀 더 주어 안정화

        try:
            ddq = np.linalg.solve(M, self.tau_input - h - damping)
        except np.linalg.LinAlgError:
            ddq = np.zeros(self.model.nv)

        if np.isnan(ddq).any():
            self.dq = np.zeros(self.model.nv)
            ddq = np.zeros(self.model.nv)

        self.dq += ddq * self.dt
        self.q = pin.integrate(self.model, self.q, self.dq * self.dt)

        # 2. Joint State Publish
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.header.frame_id = self.world_frame
        js.name = self.joint_names
        js.position = self.q.tolist()
        js.velocity = self.dq.tolist()
        self.pub_joint.publish(js)

        # 물체 연속 이동 (Sine Wave) ---
        elapsed = time.time() - self.start_time
        # Y축과 Z축으로 8자 그리듯이 천천히 이동
        offset_y = self.move_radius * math.sin(2 * math.pi * elapsed / self.move_period)
        offset_z = (self.move_radius / 2.0) * math.sin(4 * math.pi * elapsed / self.move_period)

        current_pos = self.center_pos.copy()
        current_pos[1] += offset_y
        current_pos[2] += offset_z

        # 3. Object Pose Publish
        obj_msg = PoseStamped()
        obj_msg.header.stamp = self.get_clock().now().to_msg()
        obj_msg.header.frame_id = self.world_frame
        obj_msg.pose.position.x = float(current_pos[0])
        obj_msg.pose.position.y = float(current_pos[1])
        obj_msg.pose.position.z = float(current_pos[2])
        obj_msg.pose.orientation.w = 1.0
        self.pub_object.publish(obj_msg)

        # 4. Marker Publish
        mk = Marker()
        mk.header = obj_msg.header
        mk.ns = "target_object"
        mk.id = 0
        mk.type = Marker.SPHERE
        mk.action = Marker.ADD
        mk.pose = obj_msg.pose
        mk.scale.x = self.marker_diameter
        mk.scale.y = self.marker_diameter
        mk.scale.z = self.marker_diameter
        mk.color.r, mk.color.a = 1.0, 1.0
        self.pub_marker.publish(mk)

def main(args=None):
    rclpy.init(args=args)
    rclpy.spin(PandaSimulator())
    rclpy.shutdown()

if __name__ == '__main__':
    main()