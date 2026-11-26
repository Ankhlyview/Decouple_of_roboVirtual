import detect_of_buff as db
import geometry_of_world as gw
import exchange_info as ei
import myEKF

from collections import deque # 
import numpy as np
import math
import cv2
import time

# 最后的目标是求出来烂七八糟的东西
class Fitting:
    def __init__(self,k,mode = 0,color = "blue",min_length = 30,length=50):
        self.mode = mode  # 0 为最小二乘法，1 为EKF方法
        self.origin_time = None
        self.side = color
        self.length = length
        self.min_length = min_length
        self.window_theta = deque(maxlen=length)
        self.window_blade = deque(maxlen=length)
        self.window_time = deque(maxlen=length)
        self.window_have_theta = deque(maxlen = length)

        self.X = None
        self.P = None
        self.now = None
        self.ptime = None
        self.pred_time = None
        self.now_theta = None
        self.ptheta = None
        self.pred_theta = None # 用于预测一段时间(旋转加飞行)后的值
        # self.X_theta = None
        # self.X_a = None
        # self.X_w = None
        # self.X_lambd = None
        self.Z = None
        self.have_z = None
        self.delta_angle = 0.0

        self.Detect = db.Detect(team_color=color)
        self.EKF = myEKF.EKFofBuff()

    def get_value(self,img,yaw,pitch):
        """这个就是获得值"""
        now = time.time()
        if len(self.window_time) == 0 and self.origin_time == None:
            self.origin_time = now
        self.now = now - self.origin

        blades = self.Detect.detect_process(img)
        self.window_blade.append(blades)
        self.window_time.append(now)
        index,have_target = -1,0
        for i,blade in enumerate(blades):
            if blade.state == 1:
                index = i
                have_target = 1
                break
        if have_target == 0:
            self.window_theta.clear()
            self.window_have_theta.clear()
            self.have_z = -1
            self.Z = 114
        else:
            self.window_have_theta.append(1)
            u,v = blades[i].center_x,blades[i].center_y
            point = gw.pixel_to_plane(u,v,self.k,yaw,pitch)
            theta = gw.point_to_theta(self.side,point)
            self.have_z = 1
            self.Z = theta
            self.window_theta.append(theta)

    # 这个最小二乘法太粗糙了(感觉可以进行改进)
    def Omega(self,delta):
        """最小二乘法的函数"""
        if len(self.window_time) == 0:
            return 10 # 表示这个值不存在
        elif len(self.window_time) <= self.min_length:
            return self.window_theta[len(self.window_time)-1]
        else:
            times = np.array(self.window_time,dtype = float)
            times = times - times[0]
            thetas = np.array(self.window_theta,dtype = float)
            thetas = np.unwrap(thetas)
            A = np.vstack([times,np.ones_like(times)],dtype=float).T
            k,b = np.linalg.lstsq(A,thetas,rcond=None)[0]
            target_theta = k*(times[len(times)-1]+delta)+b
            return target_theta

    def delta_theta(self,theta,ptheta):
        if theta >= 0 and ptheta >= 0:
            return theta - ptheta
        elif theta < 0 and ptheta < 0:
            return theta - ptheta
        elif theta >= 0 and ptheta < 0:
            return theta - ptheta
        else:
            return 2*math.pi + theta - ptheta

    def change_delta_angle(self,theta,ptheta):
        self.delta_angle = self.delta_theta(theta,ptheta)/(72.0/180*math.pi)*(72.0/180*math.pi)
        # 这个写法应该是不对的


    def init_ekf(self):
        pass
    # 不知道这个EKF应该怎么初始化

    def run_ekf(self,delta):
        if self.have_z == 1:
            if self.delta_theta(self.Z,self.ptheta) >= 72.0/180/0*math.pi:
                self.delta_angle = self.change_delta_angle(self.Z,self.ptheta)
            Z = (self.Z - self.delta_angle + math.pi)/(2*math.pi) - math.pi
            self.X,self.P = self.EKF.update(self.X,self.P,Z,self.ptime,self.now)
            self.ptime = self.now
            self.ptheta = self.X[0] + self.delta_angle
            self.pred_time =self.now + delta
            self.pred_theta = self.EKF.predict(self.X,self.now,self.pred_time)
            return self.ptheta
        else:
            pass
            # 不知到这个没有观测值的时候怎么写








        