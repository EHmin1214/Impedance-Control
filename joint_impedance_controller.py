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

        # 1. 로봇 모델 로드 (중력 보상을 위해 필요)
        # simulator.py와 동일한 URDF를 사용해야 합니다.
        urdf_path = os.path.join(os.getenv('HOME'), 'ros2_ws/src/simple_impedance_control/panda.urdf')
        
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()

        # 2. 제어 게인 설정 (Tuning Gains)
        
        # Kp: Stiffness (스프링 강성)
        
        # self.Kp = np.array([300.0, 300.0, 300.0, 300.0, 125.0, 75.0, 25.0])    # High Kp
        self.Kp = np.array([60.0, 60.0, 60.0, 60.0, 25.0, 15.0, 5.0])           # optimal Kp
        # self.Kp = np.array([30.0, 30.0, 30.0, 30.0, 5.0, 5.0, 5.0])            # Low Kp
        
        # Kd: Damping (감쇠)
        
        # self.Kd = np.array([5.0, 5.0, 5.0, 2.0, 2.0, 2.0, 1.0])               # Low Kd
        self.Kd = np.array([50.0, 50.0, 50.0, 20.0, 20.0, 20.0, 10.0])          # Optimal Kd
        # self.Kd = np.array([150.0, 150.0, 150.0, 120.0, 120.0, 120.0, 110.0]) # High Kd


        # 3. 목표 자세 설정 (q_des)
        # 로봇이 'ㄱ'자 모양으로 서는 자세
        self.q_home = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
        self.q_des = self.q_home.copy()

        # [추가] 움직임을 만들기 위한 시작 시간 저장
        self.start_time = self.get_clock().now().nanoseconds / 1e9

        # 4. 통신 설정
        self.pub_torque = self.create_publisher(Float64MultiArray, '/effort_controller/commands', 10)
        self.sub_joint = self.create_subscription(JointState, '/joint_states', self.joint_callback, 10)
        
        self.get_logger().info("Joint Impedance Controller Started!")

    def joint_callback(self, msg):
        # 메시지 데이터가 비어있거나 NaN이면 무시
        if not msg.position or np.isnan(msg.position).any():
            return

        # 메시지에서 데이터 추출
        q = np.array(msg.position)
        dq = np.array(msg.velocity)

        # 안전 장치: 데이터 사이즈 확인 (7축인지)
        if len(q) != 7 or len(dq) != 7:
            return
	
	# 목표 위치를 사인파로 흔들기 (Trajectory Generation)
        # --------------------------------------
        current_time = self.get_clock().now().nanoseconds / 1e9
        t = current_time - self.start_time
        
        # 기준 자세로 초기화
        self.q_des = self.q_home.copy()
	
        # 1. Joint 1 (0번 인덱스): 어깨 회전 - 살짝 움직임
        self.q_des[0] += 2.0 * np.sin(0.75 * t)

	    # 2. Joint 2 
        self.q_des[1] += 0.5 * np.cos(1.5 * t)

	    # 3. Joint 3
        self.q_des[2] += 0.3 * np.cos(1.5 * t)

        # 4. Joint 4
        self.q_des[3] += 0.3 * np.cos(1.0 * t) + 0.3 #고개 들고 있도록

	    # 5. Joint 5
        self.q_des[4] += 0.3 * np.cos(1.5 * t)

        # 6. Joint 6 (5번 인덱스): 팔꿈치/손목 - 크게 움직임
        self.q_des[5] += 0.5 * np.sin(1.0 * t)
        
	# --------------------------------------
        # [핵심] Impedance Control Law 구현
        # --------------------------------------

        # 1. 중력 보상 토크 계산 (g(q))
        pin.computeGeneralizedGravity(self.model, self.data, q)
        g_q = self.data.g

        # 2. PD 제어 (Spring-Damper System)
        # tau = Kp * (q_des - q) - Kd * dq
        tau_impedance = self.Kp * (self.q_des - q) - self.Kd * dq

        # 3. 최종 토크 합산
        tau_cmd = g_q + tau_impedance

        # --------------------------------------
        
        # 안전 장치: 토크 제한 (너무 큰 값 방지)
        max_torque = 100.0
        tau_cmd = np.clip(tau_cmd, -max_torque, max_torque)

        # 명령 전송
        msg_out = Float64MultiArray()
        msg_out.data = tau_cmd.tolist()
        self.pub_torque.publish(msg_out)

def main(args=None):
    rclpy.init(args=args)
    node = JointImpedanceController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
