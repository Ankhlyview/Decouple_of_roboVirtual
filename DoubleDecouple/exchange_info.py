import math
import numpy as np
import fitting_of_buff as fit
import geometry_of_world as gw


def get_yaw_pitch():
    pass

def get_camera_param():
    pass

def get_side():
    pass

def get_length():
    pass

def get_mode():
    pass

def get_image():
    pass

def give_home():
    # 这个是在没有识别到这个任何目标的时候，进行一个回中的操作，也可以考虑在未识别到的那个位置停留，但是感觉回中找到的概率，比较大
    pass

def give_yaw_pitch(yaw,pitch):
    pass

def get_track_delta():
    # 这个是跟踪情况下得延时，如果是零的话，就是这帧得处理后的数值
    pass

def get_pred_fix_delta():
    # 这个是返回这个预测的一些固定延时
    pass

def get_ball_speed():
    pass

def get_stable_time():
    # 这个是通过识别到一段时间认为是稳定,这个时间通常不超过1s，超过1sEKF都没得玩了
    pass

k = get_camera_param()
side = get_side()
min_length,length = get_length()
mode = get_mode()
track_delta = get_track_delta()
pred_fix_delta = get_pred_fix_delta()
speed = get_ball_speed()
stable_time = get_stable_time()
fire_time = None
fire_cmd_start_time = None
detect_start_time = None


Fit = fit.Fitting(k,mode,side,min_length,length)

def every_frame_process():
    """这个每一帧都要进行函数,要放在一个while循环中"""
    img = get_image()
    yaw,pitch = get_yaw_pitch()
    if img is None or yaw is None or pitch is None:
        raise ValueError("图像,yaw,pitch没有得到")

    theta = Fit.get_value(img,yaw,pitch)
    if theta is None:
        give_home()

    if Fit.mode is 0:  # 这个是最小二乘法得使用情况
        track_theta = Fit.Omega(track_delta)
        if track_delta is None :
            give_home()

        # 基于这个的速度不是很快的情况下，可以近似认为这个目前的位置所需要的时间就是预测需要的时间
        point = gw.target_point(side,track_theta)
        pred_delta = gw.flight_time_noair(side,point,speed)
        pred_theta = Fit.Omega(pred_delta+pred_fix_delta)
"""重新写exchange_info.py这个文件的代码，实现和ROS的通信，但是要求通信的代码和其余处理的分开，要求：对于这个最小二乘法的实现是直接预测一定时间的位姿，来实现这个追踪的效果，但是在追踪一定时间稳定后，输出预测要击打的位置和开火信号，失去目标回到这个中心等待下一个目标的出现，对于EKF这个方法是在最一开始的时候进行初始化一段时间给定一个准确的初始值后，也进行和最小二乘法相似的过程，等待时间稳定，输出预测目标，输出开火信号，失去目标回到这个中心等待下一个目标的出现，但是这个EKF的进程不停止，有必要的话可以进行一定修改fitting_of_buff的代码"""