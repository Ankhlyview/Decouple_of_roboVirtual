"""EKF for the buff / energy-turret angle tracking.

模型
----
    d(theta)/dt = K0 - a + a*sin(w*t + l),      K0 = 2.09
    theta(t)    = theta0 + (K0-a)*t + (a/w)*(cos(l) - cos(w*t+l))

状态  x = [theta, a, w, lambda]
量测  z = theta mod 2*pi + 噪声（只有角度）

接口
----
    ekf = EKFofBuff(R=sigma**2)
    X, P = ekf.update(X, P, z, pt, t)       # 预测 + 量测更新
    X, P = ekf.prediction(X, P, pt, t)      # 只预测（没有观测时用）
    theta = ekf.predict_theta(X, t, t_future)
"""
import math

import numpy as np

K0 = 2.09


class EKFofBuff:
    def __init__(self, R=1e-4, q=1e-8):
        self.H = np.array([1.0, 0.0, 0.0, 0.0])   # 一维量测，用一维向量即可
        self.R = float(R)                         # 测角噪声方差
        self.Q = np.diag([q, q, q, q])            # 过程噪声（每秒）
        self.K0 = K0
        self.I = np.eye(4)
        # 兼容旧字段
        self.state = None
        self.P = None
        self.now = -1.0

    # ------------------------------------------------------------ 工具
    @staticmethod
    def wrap(u):
        """把角度折到 (-pi, pi]。"""
        return (u + math.pi) % (2.0 * math.pi) - math.pi

    # ------------------------------------------------------------ 模型
    def f(self, X, pt, t):
        """从 pt 精确传播到 t（a、w、lambda 视为常数）。"""
        theta, a, w, lam = np.asarray(X, dtype=float)
        dt = t - pt
        if abs(w) < 1e-9:                      # w -> 0 的极限，防止除零
            return np.array([theta + (self.K0 - a) * dt + a * math.sin(lam) * dt,
                             a, w, lam])
        return np.array([
            theta + (self.K0 - a) * dt
            + a * (math.cos(w * pt + lam) - math.cos(w * t + lam)) / w,
            a, w, lam,
        ])

    def jacobian(self, X, pt, t):
        """F = d x(t) / d x(pt)。"""
        theta, a, w, lam = np.asarray(X, dtype=float)
        dt = t - pt
        if abs(w) < 1e-9:
            s, c = math.sin(lam), math.cos(lam)
            d12 = -dt + s * dt
            d13 = 0.5 * a * dt * dt * c
            d14 = a * dt * c
        else:
            phi_p = w * pt + lam
            phi_t = w * t + lam
            c_p, c_t = math.cos(phi_p), math.cos(phi_t)
            s_p, s_t = math.sin(phi_p), math.sin(phi_t)
            d12 = -dt + (c_p - c_t) / w
            # d(theta)/d(w) = a * [ (t*sin(phi_t) - pt*sin(phi_p))/w
            #                      - (cos(phi_p) - cos(phi_t))/w^2 ]
            d13 = a * ((t * s_t - pt * s_p) / w - (c_p - c_t) / (w * w))
            d14 = a * (s_t - s_p) / w
        return np.array([[1.0, d12, d13, d14],
                         [0.0, 1.0, 0.0, 0.0],
                         [0.0, 0.0, 1.0, 0.0],
                         [0.0, 0.0, dt, 1.0]])

    # ------------------------------------------------------------ 滤波
    def prediction(self, X, P, pt, t):
        """只做时间更新：X- = f(X),  P- = F P F^T + Q dt。"""
        X = self.f(X, pt, t)
        F = self.jacobian(X, pt, t)
        P = F @ np.asarray(P, dtype=float) @ F.T + self.Q * (t - pt)
        return X, 0.5 * (P + P.T)

    def update(self, X, P, z, pt, t):
        """时间更新 + 量测更新，返回 (X, P)。"""
        X, P = self.prediction(X, P, pt, t)
        y = self.wrap(float(z) - float(self.H @ X))
        S = float(self.H @ P @ self.H.T) + self.R
        K = (P @ self.H.T) / S
        X = X + K.ravel() * y
        A = self.I - np.outer(K, self.H)
        P = A @ P @ A.T + self.R * np.outer(K, K)
        return X, 0.5 * (P + P.T)

    def predict(self, X, t, pret):
        """t -> pret 的状态（4 元组）。"""
        return tuple(float(v) for v in self.f(X, t, pret))

    def predict_theta(self, X, t, pret):
        """t -> pret 的角度（标量，未卷绕）。"""
        return float(self.f(X, t, pret)[0])

    # ------------------------------------------------------------ 兼容
    def state_init(self, X, t, P=None):
        """显式初始化（P 不传时给一个保守的默认值）。"""
        self.state = np.asarray(X, dtype=float)
        self.P = (np.diag([1e-4, 1e-2, 2.5e-3, 1e-2]) if P is None
                  else np.asarray(P, dtype=float))
        self.now = t
        return self.state, self.P
