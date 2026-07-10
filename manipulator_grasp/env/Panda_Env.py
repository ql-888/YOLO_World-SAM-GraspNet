# Panda_Env.py
import os
from typing import Optional

import mujoco
import mujoco.viewer
import numpy as np
import spatialmath as sm
from spatialmath import SE3

# 与项目内抽象基类对齐（使用本仓库内的 robot.py）
from manipulator_grasp.arm.robot.robot import Robot
# 放在文件顶部其它 import 之后
try:
    import pinocchio as pin
    try:
        import example_robot_data as erd  # 优先用内置的 Panda 资源
    except Exception:
        erd = None
    _PIN_OK = True
except Exception:
    _PIN_OK = False


# ------------------------- 旋转工具函数 -------------------------
def _rotmat_to_axis_angle(R: np.ndarray):
    """
    输入: 3x3 旋转矩阵 R
    输出: (axis: (3,), angle: float)，满足 rotvec = axis * angle
    先尝试 SciPy，更稳健；若不可用则回退到纯 NumPy 公式。
    """
    R = np.asarray(R, dtype=float)
    try:
        from scipy.spatial.transform import Rotation as SciRot
        rotvec = SciRot.from_matrix(R).as_rotvec()  # 等于 axis * angle
        angle = float(np.linalg.norm(rotvec))
        if angle < 1e-12:
            return np.array([1.0, 0.0, 0.0]), 0.0
        axis = rotvec / angle
        return axis, angle
    except Exception:
        t = np.clip(np.trace(R), -1.0, 3.0)
        cos_theta = (t - 1.0) * 0.5
        cos_theta = np.clip(cos_theta, -1.0, 1.0)
        angle = float(np.arccos(cos_theta))

        if angle < 1e-12:
            return np.array([1.0, 0.0, 0.0]), 0.0

        s = np.sin(angle)
        if abs(s) < 1e-12:
            axis = np.sqrt(np.maximum(0.0, np.diag(R) + 1.0)) / np.sqrt(2.0)
            axis = np.where(np.isnan(axis), 0.0, axis)
            n = np.linalg.norm(axis)
            axis = np.array([1.0, 0.0, 0.0]) if n < 1e-12 else axis / n
            return axis, angle

        axis = np.array([
            (R[2, 1] - R[1, 2]) / (2.0 * s),
            (R[0, 2] - R[2, 0]) / (2.0 * s),
            (R[1, 0] - R[0, 1]) / (2.0 * s),
        ])
        n = np.linalg.norm(axis)
        axis = np.array([1.0, 0.0, 0.0]) if n < 1e-12 else axis / n
        return axis, angle


# ------------------------- Panda 机器人（继承 Robot） -------------------------
class PandaRobot(Robot):
    """把 Panda 通过 MuJoCo 适配成与 UR5 环境一致的 Robot 子类。"""

    def __init__(self, env, joint_names, eef_body="right_hand"):
        super().__init__()
        self.env = env
        self.m = env.mj_model
        self.d = env.mj_data
        self.joint_names = list(joint_names)
        self.eef_body = eef_body

        # 末端 body id
        try:
            self.body_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, self.eef_body)
        except Exception:
            self.body_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "right_hand")

        # 控制通道（7 关节 + 1 腱驱 gripper）
        self.nj = len(self.joint_names)  # = 7
        self.nctrl = self.nj + 1         # = 8，最后一路是夹爪
        self.q_ref = np.zeros(self.nj, dtype=float)

        # 可选基座外参（不改 MuJoCo 模型，仅对外叠加）
        self._base_offset = SE3()

        # -------- Pinocchio Panda （几何链，仅用于 FK/Jacobian）--------
        self.pin_model = None
        self.pin_data = None
        self.pin_eef_frame = None
        self._pin_joint_index = None  # 长度=7，对应 pin 配置向量的索引
        self._pin_T_corr = None  # 空间刚体变换：对齐 Pinocchio 与 MuJoCo

        if _PIN_OK:
            try:
                if erd is not None:
                    robot_pin = erd.load('panda')  # 自带 Panda URDF
                    self.pin_model = robot_pin.model
                else:
                    self.pin_model = None

                if self.pin_model is not None:
                    self.pin_data = self.pin_model.createData()
                    # EEF 帧名候选（根据你 URDF 决定）
                    for name in ['panda_hand_tcp', 'panda_hand', 'tool0', 'tcp', 'right_hand']:
                        try:
                            self.pin_eef_frame = self.pin_model.getFrameId(name)
                            break
                        except Exception:
                            pass
                    if self.pin_eef_frame is None:
                        self.pin_eef_frame = len(self.pin_model.frames) - 1

                    # 关节顺序映射：MJCF -> Pinocchio
                    pin_names = [j.name for j in self.pin_model.joints][1:]  # 跳过 universe
                    mapping = []
                    ok = True
                    for jn in self.joint_names:
                        hit = [i for i, nm in enumerate(pin_names) if
                               nm == jn or nm.replace('panda_', '') == jn.replace('panda_', '')]
                        if not hit:
                            ok = False;
                            break
                        mapping.append(hit[0] + 1)  # pin 配置索引从 1 起
                    self._pin_joint_index = np.array(mapping, dtype=int) if ok else np.arange(1, 8, dtype=int)

                    # —— 计算一次静态对齐变换 T_corr（在当前 q 下）——
                    q_now = self.get_joint().astype(float).reshape(-1)
                    # Pinocchio FK
                    q_pin = pin.neutral(self.pin_model)
                    for k, idx in enumerate(self._pin_joint_index):
                        q_pin[idx] = q_now[k]
                    pin.forwardKinematics(self.pin_model, self.pin_data, q_pin)
                    pin.updateFramePlacements(self.pin_model, self.pin_data)
                    oMf_pin = self.pin_data.oMf[self.pin_eef_frame]
                    T_pin = sm.SE3(oMf_pin.homogeneous)

                    # MuJoCo 位姿（用四元数 + 极分解）
                    mujoco.mj_forward(self.m, self.d)
                    pos = np.array(self.d.xpos[self.body_id], dtype=float)
                    quat = np.array(self.d.xquat[self.body_id], dtype=float)  # [w,x,y,z]
                    R = self._quat_to_R(quat)
                    U, _, Vt = np.linalg.svd(R);
                    R = U @ Vt
                    if np.linalg.det(R) < 0: U[:, -1] *= -1; R = U @ Vt
                    T_mj = sm.SE3.Rt(R, pos)

                    # 令：T_pin * T_corr = T_mj  =>  T_corr = T_pin.inv() * T_mj
                    self._pin_T_corr = T_pin.inv() * T_mj

            except Exception:
                self.pin_model = None
                self.pin_data = None
                self._pin_joint_index = None
                self._pin_T_corr = None

    # ------- 基座位姿 -------
    @property
    def base(self) -> SE3:
        try:
            bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "base")
        except Exception:
            bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "link0")
        pos = self.d.xpos[bid].copy()
        quat = self.d.xquat[bid].copy()  # [w, x, y, z]
        R = self._quat_to_R(quat)
        return SE3.Rt(R, pos) * self._base_offset

    def set_base(self, T: SE3):
        self._base_offset = T if isinstance(T, SE3) else SE3(T)

    # ------- 关节级 -------
    def get_joint(self) -> np.ndarray:
        q = np.zeros(self.nj)
        for i, jn in enumerate(self.joint_names):
            jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, jn)
            qadr = self.m.jnt_qposadr[jid]
            q[i] = self.d.qpos[qadr]
        return q

    # 对齐 Robot 抽象基类
    def set_robot_config(self, q: np.ndarray):
        q = np.asarray(q).ravel()
        for i, jn in enumerate(self.joint_names):
            jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, jn)
            qadr = self.m.jnt_qposadr[jid]
            self.d.qpos[qadr] = float(q[i])
        self.d.qvel[:] = 0.0
        mujoco.mj_forward(self.m, self.d)

    def move_joint(self, q_target: np.ndarray, steps: int = 300):
        q0 = self.get_joint()
        for k in range(steps):
            alpha = (k + 1) / steps
            self.env.q_ref = (1.0 - alpha) * q0 + alpha * q_target
            self.env.step()  # 内含 PD + 重力补偿
        self.set_robot_config(q_target)

    # ------- 笛卡尔级 -------
    def get_cartesian(self) -> sm.SE3:
        # —— 用 Pinocchio 几何链求 FK，并用 T_corr 对齐到 MuJoCo ——
        if self.pin_model is not None and self._pin_T_corr is not None:
            q = self.get_joint().astype(float).reshape(-1)
            q_pin = pin.neutral(self.pin_model)
            for k, idx in enumerate(self._pin_joint_index):
                q_pin[idx] = q[k]
            pin.forwardKinematics(self.pin_model, self.pin_data, q_pin)
            pin.updateFramePlacements(self.pin_model, self.pin_data)
            oMf = self.pin_data.oMf[self.pin_eef_frame]
            T_pin = sm.SE3(oMf.homogeneous)
            T_we = T_pin * self._pin_T_corr
            # 若你设置了 tool 偏置，则叠加
            return T_we * getattr(self, "_tool", sm.SE3())
        # —— 回退：MuJoCo 四元数 + 极分解 ——
        mujoco.mj_forward(self.m, self.d)
        pos = np.array(self.d.xpos[self.body_id], dtype=float)
        quat = np.array(self.d.xquat[self.body_id], dtype=float)
        R = self._quat_to_R(quat)
        U, _, Vt = np.linalg.svd(R); R = U @ Vt
        if np.linalg.det(R) < 0: U[:, -1] *= -1; R = U @ Vt
        T_we = sm.SE3.Rt(R, pos)
        return T_we * getattr(self, "_tool", sm.SE3())

    def move_cartesian(self, T_target: sm.SE3, iters: int = 160, dt: float = 0.002):
        """
        任务空间位姿跟随（单点到位）：LOCAL误差 + LOCAL雅可比 + DLS，
        并在命令下发前做三重保险：最近等价角、关节限位、每步限速。
        另外加入自适应阻尼（奇异回避）与 j7 的轻量 nullspace 偏好（防腕翻）。
        """

        def nearest_equivalent(qt, qn):
            return qn + ((qt - qn + np.pi) % (2 * np.pi) - np.pi)

        # 关节限位（以 MuJoCo 为准）
        jnt_range = np.zeros((self.nj, 2))
        for i, jn in enumerate(self.joint_names):
            jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, jn)
            jnt_range[i] = self.m.jnt_range[jid] if (self.m.jnt_limited[jid] == 1) else [-1e9, 1e9]

        q_now = self.get_joint().copy()
        MAX_STEP = 0.01  # 每步最大关节变化（rad）
        lam = 1e-3

        for _ in range(iters):
            # 当前末端（MuJoCo世界）
            p = self.d.xpos[self.body_id].copy()
            R = self.d.xmat[self.body_id].reshape(3, 3).copy()

            # 局部(body)误差：位置 + 旋转
            e_p = T_target.t - p
            dR = R.T @ T_target.R
            axis, angle = _rotmat_to_axis_angle(dR)
            e_r = R @ (axis * angle)
            err = np.hstack([e_p, e_r])
            if np.linalg.norm(err) < 1e-4:
                break

            # Body Jacobian（LOCAL）
            jacp = np.zeros((3, self.m.nv));
            jacr = np.zeros((3, self.m.nv))
            mujoco.mj_jacBody(self.m, self.d, jacp, jacr, self.body_id)
            cols = []
            for jn in self.joint_names:
                jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, jn)
                da = self.m.jnt_dofadr[jid]
                cols.append(da)
            J = np.vstack([jacp[:, cols], jacr[:, cols]])  # 6x7

            # 自适应阻尼 DLS
            U, S, Vt = np.linalg.svd(J, full_matrices=False)
            sigma_min = S[-1] if S.size > 0 else 0.0
            lam_eff = lam + 1e-3 / (sigma_min ** 2 + 1e-12)
            JT = J.T
            dq = JT @ np.linalg.solve(J @ JT + lam_eff * np.eye(6), err)

            # 轻量 nullspace：把 j7 拉向中位（防腕翻）
            q_mid = np.array([0, -0.6, 0, -2.2, 0, 1.7, 0.8], float)
            alpha = 0.05
            P = np.eye(7) - JT @ np.linalg.pinv(J @ JT) @ J
            dq += alpha * P @ (q_mid - q_now)

            # 小步 + 三重保险
            q_star = q_now + 0.5 * dq
            q_star = nearest_equivalent(q_star, q_now)
            q_star = np.clip(q_star, jnt_range[:, 0], jnt_range[:, 1])
            dq_limited = np.clip(q_star - q_now, -MAX_STEP, +MAX_STEP)
            q_safe = q_now + dq_limited

            # 下发并前进一步
            self.env.q_ref = q_safe
            self.env.step()
            q_now = q_safe.copy()

        # 对齐最终关节
        self.set_robot_config(q_now)

    def ikine(self, Tep: SE3, q0: np.ndarray = None, iters: int = 160, lam: float = 1e-3) -> np.ndarray:
        """
        DLS-IK（仅求解关节角，不做步进）。为避免副作用，结束后会恢复环境到调用前的关节。
        Tep: 目标末端位姿（SE3）
        q0:  初值（不传则用当前关节）
        返回: 关节解（np.ndarray, shape=(7,)）
        """
        # 保存当前关节，便于结束后恢复
        q_save = self.get_joint().copy()
        q = q_save.copy() if q0 is None else np.asarray(q0, dtype=float).ravel().copy()

        for _ in range(iters):
            # 将 q 写入 MuJoCo 并前向，便于取当前末端位姿与雅可比
            self.set_robot_config(q)

            # 当前末端位姿
            p = self.d.xpos[self.body_id].copy()
            R = self.d.xmat[self.body_id].reshape(3, 3).copy()

            # 误差
            e_p = Tep.t - p
            dR = R.T @ Tep.R
            axis, angle = _rotmat_to_axis_angle(dR)
            e_r = R @ (axis * angle)  # body 坐标系旋转误差
            err = np.hstack([e_p, e_r])
            if np.linalg.norm(err) < 1e-4:
                break

            # Body Jacobian（只取 7 个关节对应的列）
            jacp = np.zeros((3, self.m.nv))
            jacr = np.zeros((3, self.m.nv))
            mujoco.mj_jacBody(self.m, self.d, jacp, jacr, self.body_id)

            cols = []
            for jn in self.joint_names:
                jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, jn)
                da = self.m.jnt_dofadr[jid]
                cols.append(da)
            J = np.vstack([jacp[:, cols], jacr[:, cols]])  # 6x7

            # DLS 更新
            JT = J.T
            dq = JT @ np.linalg.solve(J @ JT + lam * np.eye(6), err)
            q = q + 0.5 * dq  # 小步长

        # 计算结束，恢复环境状态
        self.set_robot_config(q_save)
        return q

    # ------- 夹爪 -------
    def open_gripper(self):
        # 0.04 为两指总开口
        self.env.set_gripper(0.04)

    def close_gripper(self):
        self.env.set_gripper(0.0)

    # ------- 工具函数 -------
    @staticmethod
    def _quat_to_R(quat_wxyz):
        """
        MuJoCo 四元数格式为 [w, x, y, z]
        优先使用 SciPy；若缺失则回退到纯 NumPy 计算。
        """
        w, x, y, z = quat_wxyz
        try:
            from scipy.spatial.transform import Rotation as SciRot
            return SciRot.from_quat([x, y, z, w]).as_matrix()
        except Exception:
            # 纯 NumPy 四元数 -> 旋转矩阵
            ww, xx, yy, zz = w*w, x*x, y*y, z*z
            R = np.array([
                [ww + xx - yy - zz, 2*(x*y - w*z),     2*(x*z + w*y)],
                [2*(x*y + w*z),     ww - xx + yy - zz, 2*(y*z - w*x)],
                [2*(x*z - w*y),     2*(y*z + w*x),     ww - xx - yy + zz]
            ], dtype=float)
            return R



# ------------------------- Panda 手眼环境 -------------------------
class PandaEyeInHandEnv:
    """
    - 载入 scene_panda.xml（包含 panda.xml 与场景）
    - PD + 重力补偿稳定姿态
    - 手眼相机：eye_in_hand
    - 提供 self.robot（与 UR5 环境一致的接口）
    """
    def __init__(self, height=640, width=640):
        self.height = height
        self.width = width
        self.sim_hz = 500

        self.mj_model: Optional[mujoco.MjModel] = None
        self.mj_data: Optional[mujoco.MjData] = None
        self.mj_viewer: Optional[mujoco.viewer.Handle] = None
        self.rgb_renderer: Optional[mujoco.Renderer] = None
        self.depth_renderer: Optional[mujoco.Renderer] = None

        self.joint_names = [f"joint{i}" for i in range(1, 8)]
        self.finger_names = ["finger_joint1", "finger_joint2"]

        self.Q_INIT = np.array([0.0, -0.6, 0.0, -2.2, 0.0, 1.7, 0.8], dtype=float)
        self.FINGER_OPEN_DEFAULT = 0.02

        self.scene_path = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..", "assets", "scenes", "scene_panda.xml")
        )
        self.eye_camera_name = "eye_in_hand"

        # PD 参数（仅对 7 关节）
        self.nj = 7
        self.Kp = np.array([200.0] * self.nj)
        self.Kd = np.array([2.0 * np.sqrt(k) for k in self.Kp])
        self.q_ref = self.Q_INIT.copy()
        self.gripper_ctrl = 0.0

        # 与 UR5 接口对齐
        self.robot: Optional[PandaRobot] = None

    # ---------- 工具 ----------
    def _name2id(self, obj_type, name) -> int:
        return mujoco.mj_name2id(self.mj_model, obj_type, name)

    def _set_named_joint_qpos(self, name: str, val: float):
        jid = self._name2id(mujoco.mjtObj.mjOBJ_JOINT, name)
        qadr = self.mj_model.jnt_qposadr[jid]
        self.mj_data.qpos[qadr] = float(val)

    def _clamp_to_limits(self, names, q):
        q = np.asarray(q, dtype=float).copy()
        for i, name in enumerate(names):
            jid = self._name2id(mujoco.mjtObj.mjOBJ_JOINT, name)
            lo, hi = self.mj_model.jnt_range[jid]
            if (hi - lo) > 1e-9:
                q[i] = float(np.clip(q[i], lo, hi))
        return q

    # ---------- 夹爪 ----------
    def set_gripper(self, opening: float):
        opening = float(np.clip(opening, 0.0, 0.04))
        self.gripper_ctrl = opening * 255.0 / 0.04
        # 同步两指 qpos（可选）
        for fn in self.finger_names:
            try:
                self._set_named_joint_qpos(fn, opening / 2.0)  # 单指行程
            except Exception:
                pass

    # ---------- 核心控制 ----------
    def _apply_pd_with_gravity(self):
        m, d = self.mj_model, self.mj_data

        q = np.zeros(self.nj)
        qd = np.zeros(self.nj)
        dof_adr = []
        for i, jn in enumerate(self.joint_names):
            jid = self._name2id(mujoco.mjtObj.mjOBJ_JOINT, jn)
            qa = m.jnt_qposadr[jid]
            da = m.jnt_dofadr[jid]
            q[i] = d.qpos[qa]
            qd[i] = d.qvel[da]
            dof_adr.append(da)

        tau_pd = self.Kp * (self.q_ref - q) - self.Kd * qd
        mujoco.mj_rne(m, d, 0, d.qacc)  # 更新 qfrc_bias
        tau_g = np.array([d.qfrc_bias[da] for da in dof_adr])
        tau = tau_pd + tau_g

        # 前 7 路关节
        for i in range(self.nj):
            lo, hi = m.actuator_ctrlrange[i]
            d.ctrl[i] = float(np.clip(tau[i], lo, hi))
        # 第 8 路夹爪（0~255）
        lo8, hi8 = m.actuator_ctrlrange[7]
        d.ctrl[7] = float(np.clip(self.gripper_ctrl, lo8, hi8))

    # ---------- 生命周期 ----------
    def reset(self):
        if not os.path.exists(self.scene_path):
            raise FileNotFoundError(self.scene_path)

        self.mj_model = mujoco.MjModel.from_xml_path(self.scene_path)
        self.mj_data = mujoco.MjData(self.mj_model)

        # 关节初值（限幅）
        q7 = self._clamp_to_limits(self.joint_names, self.Q_INIT)
        for name, val in zip(self.joint_names, q7):
            self._set_named_joint_qpos(name, float(val))
        # 手指初值（总开口约 0.04）
        for fn in self.finger_names:
            self._set_named_joint_qpos(fn, self.FINGER_OPEN_DEFAULT)

        self.mj_data.qvel[:] = 0.0
        self.q_ref = q7.copy()
        self.set_gripper(0.04)  # 张开
        mujoco.mj_forward(self.mj_model, self.mj_data)

        # 渲染与相机
        self.rgb_renderer = mujoco.Renderer(self.mj_model, height=self.height, width=self.width)
        self.depth_renderer = mujoco.Renderer(self.mj_model, height=self.height, width=self.width)
        self.depth_renderer.enable_depth_rendering()
        self.rgb_renderer.update_scene(self.mj_data, camera=self.eye_camera_name)
        self.depth_renderer.update_scene(self.mj_data, camera=self.eye_camera_name)

        self.mj_viewer = mujoco.viewer.launch_passive(self.mj_model, self.mj_data)
        self.mj_viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.mj_viewer.sync()

        # —— 与 UR5 一致接口的 robot 对象 ——
        self.robot = PandaRobot(self, self.joint_names, eef_body="right_hand")
        self.robot.set_base(self.robot.base)
        self.robot.set_robot_config(q7)

    def set_camera(self, name: Optional[str] = None):
        if self.mj_viewer is None:
            return
        if name is None:
            self.mj_viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        else:
            try:
                cam_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_CAMERA, name)
                self.mj_viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                self.mj_viewer.cam.fixedcamid = cam_id
            except Exception:
                pass
        self.mj_viewer.sync()

    def step(self, ctrl: Optional[np.ndarray] = None):
        if ctrl is None:
            self._apply_pd_with_gravity()
        else:
            # 允许外部直接写控制（前7为力矩/力，第8为夹爪0~255）
            nu = self.mj_model.nu
            n = min(nu, ctrl.shape[0])
            self.mj_data.ctrl[:n] = ctrl[:n]
        mujoco.mj_step(self.mj_model, self.mj_data)
        if self.mj_viewer is not None:
            self.mj_viewer.sync()

    def render(self):
        self.rgb_renderer.update_scene(self.mj_data, camera=self.eye_camera_name)
        self.depth_renderer.update_scene(self.mj_data, camera=self.eye_camera_name)
        return {
            "img": self.rgb_renderer.render(),
            "depth": self.depth_renderer.render(),
        }

    def close(self):
        if self.mj_viewer is not None:
            self.mj_viewer.close(); self.mj_viewer = None
        if self.rgb_renderer is not None:
            self.rgb_renderer.close(); self.rgb_renderer = None
        if self.depth_renderer is not None:
            self.depth_renderer.close(); self.depth_renderer = None



if __name__ == "__main__":
    env = PandaEyeInHandEnv()
    env.reset()
    env.set_camera()  # 选择手眼相机 "eye_in_hand"
    # 小测试：末端上移 5 cm
    # 取香蕉位置（按 body/geom/site 名称候选逐个查找）
    def find_banana(env):
        m, d = env.mj_model, env.mj_data
        for nm, kind in [("banana", "body"), ("Banana", "body"),
                         ("banana", "geom"), ("banana_top", "site")]:
            try:
                if kind == "body":
                    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
                    return d.xpos[bid].copy()
                if kind == "geom":
                    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, nm)
                    return d.geom_xpos[gid].copy()
                if kind == "site":
                    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, nm)
                    return d.site_xpos[sid].copy()
            except Exception:
                pass
        raise RuntimeError("找不到 banana，请确认命名。")


    banana_p = find_banana(env)
    T_now = env.robot.get_cartesian()
    T_goal = sm.SE3.Rt(T_now.R, banana_p + np.array([0, 0, 0.10]))  # 保持姿态，只上方 10cm
    env.robot.move_cartesian(T_goal)

    env.robot.open_gripper()
    for _ in range(100000):
        env.step()
    env.close()
