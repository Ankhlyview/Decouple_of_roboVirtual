from __future__ import annotations
from dataclasses import dataclass
import calculate_of_air as ca

import math
import numpy as np

# 本文件大抵都是写图像和世界的转换的
"""特别提醒,本工程十分吃电控yaw和pitch的精度,压力电控..."""

gravity = 9.81 # 这个是广州市的重力加速度
ball_speed = 12 # 仿真环境的发射速度，实际得自行测量
orbital_r = 0.350 # 这个是靶中心所在的圆的半径
hub_height = 0.928 # 世界值，旋转中心的高度
plate_size = 0.195 # 未知
target_count = 5 # 一共要打的靶的个数
pingpong_m = 0.4
Cd = 0.405    ### 空气阻力系数
Rho = 1.225   ### 空气密度
pr = 0.02     ### 乒乓球半径
A = math.pi*pr*pr  ### 面积
k = Cd*Rho*A   ### 阻力系数

yaw_limit = math.pi/2
pitch_min = math.radians(-10.0)
pitch_max = math.radians(45.0)

camera_offset = np.array([0.0, 0.036, 0.075], dtype=float)     # 相机的偏差,m
muzzle_offset = np.array([0.0, 0.095, 0.0], dtype=float)       # 枪口的偏差,m
pitch_pivot_offset = np.array([0.0, 0.0, 0.145], dtype=float)  # 俯仰轴的偏差,m

R_ROS_IN_PL = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=float,
)

teams = ["blue","red"]
# 注:这个base的位置大概是yaw转轴的中心位置
team_geometry = {
    "blue":{
        "base":np.array([0.0,-2.07,0.495],dtype=float),   # 发射台的基点
        "plane_y":-0.116,    # 靶在世界坐标中的位置
        "axis":np.array([0.0,0.0,hub_height],dtype=float),  # 旋转中心的位置
        "normal":np.array([0.0,-1.0,0.0],dtype=float),  # 靶的朝向
        "base_yaw":0.0,    # 发射台初始的角度
        "forward":np.array([0.0,1.0,0.0],dtype=float), # 发射台初始的角度的方向向量
    },
    "red":{
            "base":np.array([0.0,2.07,0.495],dtype=float),
            "plane_y":0.116,
            "axis":np.array([0.0,0.0,hub_height],dtype=float),
            "normal":np.array([0.0,1.0,0.0],dtype=float),
            "base_yaw":math.pi,
            "forward":np.array([0.0,-1.0,0.0],dtype=float),
        },
}

def check_side(team):
    if team not in teams:
        raise ValueError("根本就没有这样的队伍")
    return team

def geometry_init(side):
    return team_geometry[check_side(side)]


def wrap_pi(angle):
    """这个是限制角度的函数"""
    return (angle+math.pi)%(2*math.pi)-math.pi

def rot_z(angle):
    """绕 Z 轴旋转的矩阵（yaw 用）"""
    Sin,Cos = math.sin(angle),math.cos(angle)
    return np.array([[Cos,-Sin,0.0],[Sin,Cos,0.0],[0.0,0.0,1.0]])

def rot_x(angle):
    """绕 X 轴旋转的矩阵（pitch 用）"""
    Sin,Cos = math.sin(angle),math.cos(angle)
    return np.array([[1.0,0.0,0.0],[0.0,Cos,-Sin],[0.0,Sin,Cos]])

def quat_to_matrix(q) -> np.ndarray:
    """四元数转成旋转矩阵"""
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )

def matrix_to_quat(r: np.ndarray):
    """旋转矩阵转成四元数"""
    m = np.asarray(r, dtype=float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / max(np.linalg.norm(q), 1e-12)

class Pose:
    """位姿的所有参数"""
    def __init__(self,position,yaw,pitch,rotation):
        self.position = position
        self.yaw = yaw
        self.pitch = pitch
        self.rotation = rotation # 这个是从相机矩阵到世界矩阵旋转矩阵

def pitch_link_origin(side:str,yaw:float,pitch:float)->np.ndarray:
    g = geometry_init(side)
    pivot = g["base"] + pitch_pivot_offset
    rotation_matrix = rot_z(g["base_yaw"]+float(yaw)) @ rot_x(float(pitch))
    return pivot + rotation_matrix @ (g["base"] - pivot)

def camera_pose(side: str, yaw: float, pitch: float):
    g = geometry_init(side)
    rotation_matrix = rot_z(g["base_yaw"] + float(yaw)) @ rot_x(float(pitch))
    position = pitch_link_origin(side, yaw, pitch) + rotation_matrix @ camera_offset
    return Pose(position=position,yaw=yaw,pitch=pitch, rotation=rotation_matrix @ R_ROS_IN_PL)

def pixel_ray(u:float,v:float,k)->np.ndarray:
    """这个相机坐标系的方向单位向量,相机的指向的自己的z轴"""
    fx, fy = float(k[0]), float(k[4])
    cx, cy = float(k[2]), float(k[5])
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError("invalid camera intrinsics")
    ray = np.array([(float(u) - cx) / fx, (float(v) - cy) / fy, 1.0])
    return ray / np.linalg.norm(ray)

def ray_plane(campose,direction,plane_y,min_t=1,max_t=20):
    """一个射线和一个平面的交点,direction是这个射线在世界坐标系下的方向向量"""
    if abs(direction[1])<1e-9:
        return None
    t = (plane_y - campose.position[1])/direction[1]
    if t < min_t or t > max_t:
        return None
    return campose.position+t*direction

def pixel_to_plane(u,v,k,side,yaw,pitch):
    """将像素坐标的uv换成世界坐标"""
    cam = camera_pose(side,yaw,pitch)
    direction = cam.rotation@pixel_ray(u,v,k)
    return ray_plane(cam,direction,geometry_init(side)["plane_y"])

def world_to_pixel(point,k,side,yaw,pitch):
    """将一个世界位置转成现在相机的像素坐标"""
    cam = camera_pose(side,yaw,pitch)
    local = cam.rotation.T@(np.asarray(point,dtype = float)-cam.position)
    depth = float(local[2])
    if depth < 1e-6:
        return None
    fx,fy,cx,cy = float(k[0]),float(k[4]),float(k[2]),float(k[5])
    return (cx+fx*local[0]/depth,cy+fy*local[1]/depth,depth)

def target_point(side,theta):
    """从一个角度中读出来一个靶字的世界坐标（圆心在 axis，半径为 orbital_r）"""
    g = geometry_init(side)
    return np.array([
        g["axis"][0] + orbital_r*math.cos(theta),
        g["plane_y"],
        g["axis"][2] + orbital_r*math.sin(theta)
    ],dtype = float)

def point_to_theta(side: str, point: np.ndarray) -> float:
    """上面函数的逆"""
    g = geometry_init(side)
    return math.atan2(float(point[2]) - g["axis"][2],
                      float(point[0]) - g["axis"][0])

def snap_to_orbit(side: str, point: np.ndarray):
    """角度吸附函数"""
    theta = point_to_theta(side, point)
    snapped = target_point(side, theta)
    return snapped, theta, float(np.linalg.norm(np.asarray(point) - snapped))

def target_quaternion(side: str, theta: float):
    g = geometry_init(side)
    x_axis = np.array([math.cos(theta), 0.0, math.sin(theta)])
    z_axis = g["normal"]
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= max(np.linalg.norm(y_axis), 1e-12)
    rotation = np.column_stack([x_axis, y_axis, z_axis])
    return matrix_to_quat(rotation)

def yaw_from_delta_noair(side,dx,dy):
    """从这个枪口和目标的相对差,计算绝对的yaw(相对于yaw_base)"""
    g = geometry_init(side)
    fx,fy = float(g["forward"][0]),float(g["forward"][1])
    return math.atan2(fx*dy-fy*dx,fx*dx+fy*dy)

def pitch_from_delta_noair(horizontal, dz, speed):
    """无空气阻力的模型,返回绝对pitch"""
    # 依旧判断滚木
    if speed <= 0.0:
        raise ValueError("speed must be positive")
    if horizontal < 1e-6:
        return pitch_max if dz > 0.0 else pitch_min

    def height_error(theta: float) -> float:
        c = math.cos(theta)
        return (horizontal * math.tan(theta)
                - 0.5 * gravity * horizontal * horizontal / (speed * speed * c * c)
                - dz)

    lo, hi = pitch_min, pitch_max
    if height_error(lo) > 0.0:
        return lo
    if height_error(hi) < 0.0:
        return hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if height_error(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

def pitch_from_delta_air(horizontal, dz, speed):
    """含有空气阻力的模型"""
    if speed <= 0.0:
            raise ValueError("speed must be positive")
    if horizontal < 1e-6:
        return pitch_max if dz > 0.0 else pitch_min
    pl,ph = pitch_min, pitch_max
    for _ in range(60):
        mid = 0.5*(pl+ph)
        cal_dz,_ = ca.y_at_x(speed,mid,k,pingpong_m,horizontal,gravity,False)
        if  cal_dz >= dz:
            ph = mid
            pl = pl
        else:
            ph = ph
            pl = mid
    return 0.5*(ph+pl)

def muzzle_position(side: str, yaw: float, pitch: float) -> np.ndarray:
    """解算枪口的位置"""
    g = geometry_init(side)
    r_pl = rot_z(g["base_yaw"] + float(yaw)) @ rot_x(float(pitch))
    return pitch_link_origin(side, yaw, pitch) + r_pl @ muzzle_offset

def aim_at(side, point, speed, yaw0, pitch0, iterations: int = 3):
    """迭代求解击中 point 需要的 (yaw, pitch)。

    每轮用当前 (yaw, pitch) 算枪口位置，再反解指向；pitch 用无空气阻力
    弹道方程二分求解，最后夹到云台限位内。
    """
    point = np.asarray(point, dtype=float)
    yaw, pitch = float(yaw0), float(pitch0)
    for _ in range(max(1, int(iterations))):
        muzzle = muzzle_position(side, yaw, pitch)
        dx, dy, dz = point - muzzle
        yaw = yaw_from_delta_noair(side, dx, dy)
        horizontal = math.hypot(dx, dy)
        pitch = pitch_from_delta_noair(horizontal, dz, speed)
    yaw = max(-yaw_limit, min(yaw_limit, yaw))
    pitch = max(pitch_min, min(pitch_max, pitch))
    return yaw, pitch

def flight_time_noair(side: str, point, speed: float = ball_speed) -> float:
    """飞行时间的解算"""
    point = np.asarray(point, dtype=float)
    g = geometry_init(side)
    muzzle = g["base"] + muzzle_offset
    horizontal = math.hypot(point[0] - muzzle[0], point[1] - muzzle[1])
    return max(0.0, horizontal / max(speed, 1e-6))# 依旧比较滚木()