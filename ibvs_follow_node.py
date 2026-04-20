#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import numpy as np
import os
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float64MultiArray
import pinocchio as pin

def quat_to_rot(qx, qy, qz, qw):
    quat = pin.Quaternion(qw, qx, qy, qz)
    return quat.toRotationMatrix()

def pose_to_SE3(pose_msg):
    p = pose_msg.pose.position
    o = pose_msg.pose.orientation
    R = quat_to_rot(o.x, o.y, o.z, o.w)
    t = np.array([p.x, p.y, p.z], dtype=float)
    return pin.SE3(R, t)

def skew(v):
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)

def adjoint_SE3(T):
    R = np.array(T.rotation, dtype=float)
    p = np.array(T.translation, dtype=float).reshape(3)
    Ad = np.zeros((6, 6), dtype=float)
    Ad[0:3, 0:3] = R
    Ad[3:6, 3:6] = R
    Ad[3:6, 0:3] = skew(p) @ R
    return Ad

class IBVSFollowNode(Node):
    def __init__(self):
        super().__init__('ibvs_follow_node')

        self.declare_parameter('urdf_path', os.path.join(os.getenv('HOME'), 'ros2_ws/src/simple_impedance_control/panda.urdf'))
        self.declare_parameter('ee_frame', 'fer_link8')
        
        # Gain & Speed Settings
        self.declare_parameter('lambda', 20.0)      
        self.declare_parameter('mu_L', 1e-4)        
        self.declare_parameter('mu_J', 1e-5)        
        self.declare_parameter('max_qdot', 15.0)     
        
        self.declare_parameter('camera_in_ee_translation', [0.0, 0.0, 0.0])
        self.declare_parameter('camera_in_ee_rpy', [0.0, 0.0, 0.0]) 
        self.declare_parameter('object_size', 0.08)
        
        # 목표 거리 설정 
        self.declare_parameter('target_dist', 0.2) 

        urdf_path = self.get_parameter('urdf_path').get_parameter_value().string_value
        self.ee_frame = self.get_parameter('ee_frame').get_parameter_value().string_value
        self.lam = float(self.get_parameter('lambda').value)
        self.mu_L = float(self.get_parameter('mu_L').value)
        self.mu_J = float(self.get_parameter('mu_J').value)
        self.max_qdot = float(self.get_parameter('max_qdot').value)
        self.target_dist = float(self.get_parameter('target_dist').value)

        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()
        self.ee_fid = self.model.getFrameId(self.ee_frame)

        t = np.array(self.get_parameter('camera_in_ee_translation').value, dtype=float)
        rpy = np.array(self.get_parameter('camera_in_ee_rpy').value, dtype=float)
        R = pin.rpy.rpyToMatrix(float(rpy[0]), float(rpy[1]), float(rpy[2]))
        self.T_ee_cam = pin.SE3(R, t)

        # 3D Feature Points (Object Frame)
        a = float(self.get_parameter('object_size').value)
        half = a / 2.0
        self.Po = [
            np.array([+half, +half, 0.0]), np.array([+half, -half, 0.0]),
            np.array([-half, +half, 0.0]), np.array([-half, -half, 0.0]),
        ]

        self.s_star = self.compute_desired_features(self.target_dist)
        self.get_logger().info(f"Target Features Set! Aiming for Z={self.target_dist}m, Top-down view.")

        self.q = None
        self.dq = None
        self.Two = None
        self.last_t = None
        self.print_timer = 0.0

        self.sub_js = self.create_subscription(JointState, '/joint_states', self.cb_joint, 10)
        self.sub_obj = self.create_subscription(PoseStamped, '/object_pose', self.cb_object, 10)
        self.pub_qdes = self.create_publisher(Float64MultiArray, '/joint_position_target', 10)

        self.get_logger().info("IBVSFollowNode started (Vertical Top-Down Mode).")

    def compute_desired_features(self, z_d):
       
        s_des = []
        for P in self.Po:
            # P = [x, y, 0]
            # Projected: x/z_d, y/z_d
            s_des += [P[0]/z_d, P[1]/z_d]
        return np.array(s_des)

    def cb_joint(self, msg: JointState):
        if not msg.position or np.isnan(msg.position).any(): return
        q = np.array(msg.position, dtype=float)
        if len(q) < 7: return
        self.q = q[:7]
        self.step_control()

    def cb_object(self, msg: PoseStamped):
        self.Two = pose_to_SE3(msg)

    def step_control(self):
        if self.q is None or self.Two is None: return

        now = self.get_clock().now().nanoseconds / 1e9
        if self.last_t is None: self.last_t = now; return
        dt = float(np.clip(now - self.last_t, 1e-4, 0.1))
        self.last_t = now

        # Dynamics Update
        pin.forwardKinematics(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)
        pin.computeJointJacobians(self.model, self.data, self.q)
        
        T_we = self.data.oMf[self.ee_fid]
        T_wc = T_we * self.T_ee_cam
        
        # Feature Projection (Current View)
        T_co = T_wc.inverse() * self.Two
        s_list, Zs_list = [], []
        for P in self.Po:
            Pc = T_co.act(P)
            X, Y, Z = Pc[0], Pc[1], Pc[2]
            # Z가 너무 작으면 발산하므로 안전장치
            Z_safe = max(Z, 0.05) 
            s_list += [X/Z_safe, Y/Z_safe]
            Zs_list.append(Z)
        s, Zs = np.array(s_list), np.array(Zs_list)
        min_Z = np.min(Zs)

        # IBVS Control
        e = s - self.s_star
        L = np.zeros((8, 6))
        for i in range(4):
            x, y, Z = s[2*i], s[2*i+1], Zs[i] if Zs[i] > 0.05 else 0.1
            L[2*i:2*i+2, :] = np.array([[-1/Z,0,x/Z,x*y,-(1+x*x),y], [0,-1/Z,y/Z,(1+y*y),-x*y,-x]])

        L_inv = self.damped_pinv(L, self.mu_L)
        v_c = -self.lam * (L_inv @ e)

        # Velocity Transform
        T_ec = self.T_ee_cam.inverse()
        v_e = adjoint_SE3(T_ec) @ v_c

        # Joint Command
        J = pin.getFrameJacobian(self.model, self.data, self.ee_fid, pin.ReferenceFrame.LOCAL)
        J_inv = self.damped_pinv(J, self.mu_J)
        
        qdot = J_inv @ v_e
        qdot = np.clip(qdot, -self.max_qdot, self.max_qdot)
        q_des = self.q + qdot * dt
        
        msg = Float64MultiArray()
        msg.data = q_des.tolist()
        self.pub_qdes.publish(msg)

        if now - self.print_timer > 1.0:
            self.print_timer = now
            self.get_logger().info(f"|e|: {np.linalg.norm(e):.4f}, |qdot|: {np.linalg.norm(qdot):.4f}, Current Z: {min_Z:.2f} -> Target: {self.target_dist}m")

    def damped_pinv(self, A, mu):
        return A.T @ np.linalg.inv(A @ A.T + (mu**2)*np.eye(A.shape[0]))

def main(args=None):
    rclpy.init(args=args)
    rclpy.spin(IBVSFollowNode())
    rclpy.shutdown()

if __name__ == '__main__':
    main()