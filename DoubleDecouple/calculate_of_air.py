import numpy as np
from scipy.integrate import solve_ivp

def y_at_x(V, theta_deg, k, m, x_target, g=9.81, return_landing=False):
    """
    二次空气阻力 F = k * v^2 下的抛体运动。

    参数
    ----
    V          : 初速度大小 (m/s)
    theta_deg  : 抛射角，单位：度
    k          : 阻力系数，F = k*v^2，单位 kg/m
    m          : 球的质量 (kg)
    x_target   : 要求的水平距离 (m)
    g          : 重力加速度 (m/s^2)
    return_landing : 是否同时返回落地水平距离

    返回
    ----
    y          : 水平距离为 x_target 时的高度；若已落地则返回 None
    landing_x  : 若 return_landing=True，返回落地水平距离（未落地则为 None）
    """
    theta = np.deg2rad(theta_deg)

    u0 = V * np.cos(theta)   # 初始水平速度
    if u0 <= 0:
        raise ValueError("需要水平分速度 > 0，请让 0 < theta < 90 度")
    if x_target < 0:
        raise ValueError("x_target 应 >= 0")
    if x_target == 0:
        return (0.0, 0.0) if return_landing else 0.0

    # 状态变量：[y, p, u]
    # p = dy/dx = v_y / v_x
    # u = v_x
    def rhs(x, s):
        y, p, u = s
        return [
            p,                              # dy/dx = p
            -g / u**2,                      # dp/dx = -g / v_x^2
            -(k / m) * u * np.sqrt(1 + p**2)  # du/dx = -(k/m) u sqrt(1+p^2)
        ]

    # 落地事件：y=0，且从正到负
    def hit_ground(x, s):
        if x < 1e-12:      # 避免初始点 y=0 被误判为落地
            return 1.0
        return s[0]

    hit_ground.terminal = True
    hit_ground.direction = -1

    s0 = [
        0.0,                 # y(0)=0
        np.tan(theta),       # p(0)=tan(theta)
        u0                   # u(0)=V*cos(theta)
    ]

    sol = solve_ivp(
        rhs,
        (0.0, x_target),
        s0,
        events=hit_ground,
        dense_output=True,
        rtol=1e-10,
        atol=1e-12
    )

    landing_x = sol.t_events[0][0] if sol.t_events[0].size > 0 else None

    # 如果 x_target 已经超过落地距离，则飞行中不存在该 x 处的 y
    if landing_x is not None and x_target > landing_x + 1e-9:
        if return_landing:
            return None, landing_x
        return None

    y = sol.sol(x_target)[0]

    if return_landing:
        return y, landing_x
    return y


# ================== 示例 ==================
if __name__ == "__main__":
    V = 10.0          # 初速度 m/s
    theta_deg = 45.0  # 抛射角 45°
    k = 0.01          # 阻力系数
    m = 0.0027        # 乒乓球质量约 2.7 g
    x = 5.0           # 水平距离 m

    y, landing_x = y_at_x(V, theta_deg, k, m, x, g=9.81, return_landing=True)

    if y is None:
        print(f"在 x={x} m 处球已经落地。落地水平距离约为 {landing_x:.3f} m")
    else:
        print(f"x={x} m 时，y={y:.6f} m")
        print(f"落地水平距离约为 {landing_x:.3f} m" if landing_x else "未落地")