import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
import pinocchio as pin
import numpy as np
import os
from ament_index_python.packages import get_package_share_directory

class PandaSimulator(Node):
    def __init__(self):
        super().__init__('panda_simulator')
        
        # 1. URDF 로드
        pkg_path = os.path.join(os.getenv('HOME'), 'ros2_ws/src/simple_impedance_control')
        urdf_path = os.path.join(pkg_path, 'panda.urdf')
        
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()
        
        # 2. 로봇 상태 초기화
        self.q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]) # 초기 자세
        self.dq = np.zeros(self.model.nv)
        self.tau_input = np.zeros(self.model.nv) 

        # 시간 측정을 위한 변수 초기화
        self.start_time = self.get_clock().now().nanoseconds / 1e9

        # 3. 통신 설정
        self.create_subscription(Float64MultiArray, '/effort_controller/commands', self.torque_callback, 10)
        self.pub_joint = self.create_publisher(JointState, '/joint_states', 10)
        
        # 4. 물리 연산 타이머 (2000Hz - 더 안정적)
        self.dt = 0.0005 
        self.timer = self.create_timer(self.dt, self.physics_loop)
        
        self.get_logger().info("Panda Simulator Started!")

    def torque_callback(self, msg):
        if len(msg.data) == 7:
            self.tau_input = np.array(msg.data)

    def physics_loop(self):
        # 현재 시간 계산 (시뮬레이터 시작 후 경과 시간)
        current_now = self.get_clock().now().nanoseconds / 1e9
        t = current_now - self.start_time

        # 외란(Disturbance) 
        tau_ext = np.zeros(self.model.nv)
        
        # 5초마다 4번 관절(팔꿈치)을 80Nm 힘으로 1초간 밉니다.
        cycle = int(t) % 5
        if cycle == 4: # 4초, 9초, 14초... 에 작동
            tau_ext[3] = 80.0  # Joint 4 (Elbow)
            tau_ext[5] = 40.0  # Joint 6 (Elbow)
            # 로그 출력
            if int(t * 10) % 5 == 0:
                self.get_logger().warn(f"⚠️ KICK! External Force Applied! (Time: {t:.1f}s)")

        # --- Pinocchio 물리 엔진 ---
        M = pin.crba(self.model, self.data, self.q)
        h = pin.rnea(self.model, self.data, self.q, self.dq, np.zeros(self.model.nv))
        
        # 안정화 (Regularization)
        M += np.eye(self.model.nv) * 0.05
        damping = 0.5 * self.dq 
        
        # Forward Dynamics: ddq = M_inv * (tau_ctrl + tau_ext - h - damping)
        try:
            ddq = np.linalg.solve(M, self.tau_input + tau_ext - h - damping)
        except np.linalg.LinAlgError:
            ddq = np.zeros(self.model.nv)

        # NaN 안전 장치
        if np.isnan(ddq).any():
            self.get_logger().error("NaN detected! Resetting...")
            ddq = np.zeros(self.model.nv)
            self.dq = np.zeros(self.model.nv)

        # 적분
        self.dq += ddq * self.dt
        self.q = pin.integrate(self.model, self.q, self.dq * self.dt)

        # JointState 발행
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = ['fer_joint1', 'fer_joint2', 'fer_joint3', 'fer_joint4', 
                    'fer_joint5', 'fer_joint6', 'fer_joint7']
        msg.position = self.q.tolist()
        msg.velocity = self.dq.tolist()
        self.pub_joint.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = PandaSimulator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
