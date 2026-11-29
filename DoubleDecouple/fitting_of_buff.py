from collections import deque

import math
import time

import numpy as np

import detect_of_buff as db
import geometry_of_world as gw
import myEKF

try:                       # exchange_info 目前还是占位文件，导入失败也不影响本模块
    import exchange_info as ei
except Exception:          # noqa: BLE001
    ei = None


class Fitting:
    def __init__(self, k, mode=0, color="blue", min_length=30, length=50):
        self.mode = mode                  # 0 最小二乘, 1 EKF
        self.k = None if k is None else np.asarray(k, dtype=float)   # 相机内参
        self.side = color
        self.length = int(length)
        self.min_length = int(min_length)

        self.origin_time = None
        self.reset_gap = 0.5              # 丢靶超过这么久就清空窗口

        self.window_theta = deque(maxlen=self.length)
        self.window_blade = deque(maxlen=self.length)
        self.window_time = deque(maxlen=self.length)
        self.window_have_theta = deque(maxlen=self.length)

        self.X = None
        self.P = None
        self.now = None
        self.ptime = None
        self.pred_time = None
        self.now_theta = None
        self.ptheta = None
        self.pred_theta = None            # 旋转 + 飞行时间之后的预测角

        self.Z = None
        self.have_z = None
        self.delta_angle = 0.0            # 换靶造成的 72° 整数倍偏移

        self.Detect = db.Detect(team_color=color)
        self.EKF = myEKF.EKFofBuff()
        self.ekf_ready = 0
    # ------------------------------------------------------------------
    #  取数
    # ------------------------------------------------------------------
    def get_value(self, img, yaw, pitch):
        """采一帧：检测 -> 像素转角度 -> 入窗。返回本帧角度，没有目标返回 None。"""
        now = time.time()
        if self.origin_time is None:
            self.origin_time = now
        self.now = now - self.origin_time

        blades = self.Detect.detect_process(img)
        self.window_blade.append(blades)

        if self.k is None:                      # 还没收到 camera_info
            self.have_z = -1
            self.Z = 114.0
            return None

        target = None
        for blade in blades:
            if blade.state == 1:
                target = blade
                break

        if target is None:
            self.have_z = -1
            self.Z = 114.0                      # 哨兵：本帧没有观测
            # 丢靶太久就重开窗口，保证 theta / time 一一对应
            if self.window_time and self.now - self.window_time[-1] > self.reset_gap:
                self.window_theta.clear()
                self.window_time.clear()
                self.window_have_theta.clear()
            return None

        point = gw.pixel_to_plane(target.center_x, target.center_y,
                                  self.k, self.side, yaw, pitch)
        if point is None:                       # 射线没打到靶平面
            self.have_z = -1
            self.Z = 114.0
            return None

        theta = gw.point_to_theta(self.side, point)
        self.have_z = 1
        self.Z = theta
        self.now_theta = theta
        self.window_theta.append(theta)
        self.window_time.append(self.now)
        self.window_have_theta.append(1)
        return theta


    def Omega(self, delta):
        """用窗口里的 (t, theta) 拟合直线，外推 delta 秒后的角度。"""
        n = len(self.window_theta)
        if n == 0:
            return None                         # 哨兵：没有数据
        if n < max(3, self.min_length):
            return float(self.window_theta[-1])
        t = np.asarray(self.window_time, dtype=float)
        th = np.unwrap(np.asarray(self.window_theta, dtype=float))
        A = np.vstack([t - t[0], np.ones(n)]).T
        k, b = np.linalg.lstsq(A, th, rcond=None)[0]
        return float(k * (t[-1] - t[0] + delta) + b)

    # ------------------------------------------------------------------
    #  换靶（5 个靶，间隔 72°）
    # ------------------------------------------------------------------
    def delta_theta(self, theta, ptheta):
        """从 ptheta 到 theta 的最短有符号角差，落在 (-pi, pi]。"""
        return (float(theta) - float(ptheta) + math.pi) % (2.0*math.pi) - math.pi

    def change_delta_angle(self, theta, ptheta):
        """残差超过半个靶距(36°)就认为换了块靶，把 delta_angle 调 72° 的整数倍。"""
        step = 2.0 * math.pi / 5.0
        jump = self.delta_theta(float(theta) - self.delta_angle, float(ptheta))
        if abs(jump) > 0.5 * step:
            self.delta_angle += step * round(jump / step)
        return self.delta_angle

    # ------------------------------------------------------------------
    #  EKF：初始化 + 逐帧运行
    # ------------------------------------------------------------------
    def init_ekf(self):
        ekf = self.EKF
        K0 = ekf.K0
        ts = np.asarray(self.window_time, dtype=float)
        zs = np.asarray(self.window_theta, dtype=float)
        m = int(min(ts.size, zs.size))
        if m < 5:
            return False
        ts, zs = ts[-m:], zs[-m:]

        # 时间基准：只有 time.time() 的绝对时间戳才需要减 origin_time
        if ts[-1] > 1e6:
            if self.origin_time is None:
                self.origin_time = float(ts[0])
            ts = ts - float(self.origin_time)
        t_end = float(ts[-1])

        # 拼角度：去掉 2*pi 回绕；72°*5 = 360°，一次取模同时处理换靶和回绕
        step = 2.0 * math.pi / 5.0
        d = np.diff(zs)
        d = d - step * np.round(d / step)
        zu = zs[0] + np.concatenate(([0.0], np.cumsum(d)))

        dth = np.diff(zu)
        dts = np.diff(ts)
        sts = ts[:-1] + ts[1:]

        def scan(a_vals, w_vals, lam_grid):
            """固定 a、w 网格，对 λ 向量化求解，返回 (err2, a, w, lam)。"""
            out = (float("inf"), 0.0, 0.0, 0.0)
            for a in a_vals:
                base = dth - (K0 - a) * dts
                for w in w_vals:
                    amp = (2.0 * a / w) * np.sin(w * dts / 2.0)
                    phase = (w * sts / 2.0)[:, None] + lam_grid[None, :]
                    e = base[:, None] - amp[:, None] * np.sin(phase)
                    e2 = np.einsum("ij,ij->j", e, e)
                    j = int(np.argmin(e2))
                    if e2[j] < out[0]:
                        out = (float(e2[j]), float(a), float(w),
                               float(lam_grid[j]))
            return out

        # 粗网格：a、w 用题设区间，λ 覆盖整圈（0 和 2π 等价，去掉端点）
        best = scan(np.linspace(0.78, 1.045, 11),
                    np.linspace(1.884, 2.000, 11),
                    np.linspace(0.0, 2.0 * math.pi, 21, endpoint=False))

        # 两轮局部细化，把网格量化误差压掉（半径每轮缩小 4 倍）
        da, dw, dl = 0.0130, 0.0058, 0.150
        for _ in range(2):
            _, a0, w0, l0 = best
            best = scan(np.linspace(max(0.78, a0 - da), min(1.045, a0 + da), 9),
                        np.linspace(max(1.884, w0 - dw), min(2.000, w0 + dw), 9),
                        np.linspace(l0 - dl, l0 + dl, 9))
            da, dw, dl = da / 4.0, dw / 4.0, dl / 4.0

        e2, a0, w0, lam0 = best
        theta_end = float(zu[-1])
        # 差分残差的方差 ≈ 2σ²（两个噪声样本相减）
        sig_theta = max(math.sqrt(2.0 * e2 / m), 1e-3)

        self.X = np.array([theta_end, a0, w0, lam0], dtype=float)
        self.P = np.diag([sig_theta**2, 0.08**2, 0.05**2, 0.30**2])
        self.ptime = t_end
        self.now = t_end
        self.ptheta = ekf.wrap(theta_end)
        self.pred_time = t_end
        self.pred_theta = self.ptheta
        return True

    def run_ekf(self, delta):
        if self.X is None or self.P is None:
            return self.pred_theta
        if self.now is None or self.ptime is None or self.now < self.ptime:
            return self.pred_theta

        ekf = self.EKF

        if self.have_z == 1:
            # ---- 有观测 ----
            self.change_delta_angle(self.Z, self.ptheta)
            z_used = ekf.wrap(float(self.Z) - self.delta_angle)
            self.X, self.P = ekf.update(self.X, self.P, z_used,
                                        self.ptime, self.now)
            self.ptheta = ekf.wrap(float(self.X[0]))
        else:
            # ---- 无观测：只做时间更新 ----
            self.X, self.P = ekf.prediction(self.X, self.P,
                                            self.ptime, self.now)

        self.ptime = self.now
        self.pred_time = self.now + delta
        self.pred_theta = ekf.predict_theta(self.X, self.now, self.pred_time)
        return self.pred_theta
