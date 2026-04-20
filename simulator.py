import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
import pinocchio as pin
import numpy as np
import time
import os
from ament_index_python.packages import get_package_share_directory

class PandaSimulator(Node):
    def __init__(self):
        super().__init__('panda_simulator')
        
        # 1. URDF 로드 (Pinocchio용)
        pkg_path = os.path.join(os.getenv('HOME'), 'ros2_ws/src/simple_impedance_control')
        urdf_path = os.path.join(pkg_path, 'panda.urdf')
        
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()
        
        # 2. 로봇 상태 초기화
        self.q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]) # 초기 자세
        self.dq = np.zeros(self.model.nv)
        self.tau_input = np.zeros(self.model.nv) # 컨트롤러에서 받는 토크

        # 3. 통신 설정
        # (1) 컨트롤러가 보내는 토크 받기
        self.create_subscription(Float64MultiArray, '/effort_controller/commands', self.torque_callback, 10)
        # (2) 현재 로봇 상태(위치/속도) RViz와 컨트롤러에게 보내기
        self.pub_joint = self.create_publisher(JointState, '/joint_states', 10)
        
        # 4. 물리 연산 타이머 (1000Hz)
        self.dt = 0.001 
        self.timer = self.create_timer(self.dt, self.physics_loop)
        self.get_logger().info("Panda Simulator Started!")

    def torque_callback(self, msg):
        if len(msg.data) == 7:
            self.tau_input = np.array(msg.data)

    def physics_loop(self):
        # --- Pinocchio 물리 엔진 ---
        
        # 1. 동역학 항 계산
        # M(q) * ddq + h(q, dq) = tau
        M = pin.crba(self.model, self.data, self.q)
        h = pin.rnea(self.model, self.data, self.q, self.dq, np.zeros(self.model.nv))
        
        # 수치 안정성을 위한 Regularization (질량 행렬이 0이 되는 것을 방지)
        M += np.eye(self.model.nv) * 0.05  # 대각 성분에 0.05 추가
        
        # 2. 가속도 계산 (Forward Dynamics)
        damping = 0.5 * self.dq 
        
        try:
            ddq = np.linalg.solve(M, self.tau_input - h - damping)
        except np.linalg.LinAlgError:
            self.get_logger().error("Matrix inversion failed!")
            ddq = np.zeros(self.model.nv)

        # 3. NaN(숫자 아님) 발생 시 안전 장치
        if np.isnan(ddq).any():
            self.get_logger().warn("NaN detected in dynamics! Resetting velocity...")
            ddq = np.zeros(self.model.nv)
            self.dq = np.zeros(self.model.nv)

        # 4. 적분
        self.dq += ddq * self.dt
        self.q = pin.integrate(self.model, self.q, self.dq * self.dt)

        # 5. JointState 발행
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
