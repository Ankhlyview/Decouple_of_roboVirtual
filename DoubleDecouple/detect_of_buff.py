from __future__ import annotations
from typing import List,Sequence,Tuple
from dataclasses import dataclass

import math
import cv2
import numpy as np

team_hsv = {"blue":((93,120,150),(117,255,255)),"red":((0,150,150),(8,255,255))}


class Bar:
    def __init__(self,center_x,center_y,area):
        self.center_x = center_x
        self.center_y = center_y
        self.area = area


class Blade:
    def __init__(self,state,center_x,center_y,num_bars,area,Bars):
        self.state = state
        self.center_x = center_x
        self.center_y = center_y
        self.num_bars = num_bars
        self.area = area
        self.Bars = Bars

class Detect:
    def __init__(self,team_color="blue",hsv = team_hsv["blue"],min_bar_area = 45.0,max_bar_area = 1000.0,cluster_dist = 85.0):
        self.color = team_color
        if hsv is not None:
            (lower,higher) = hsv
        else:
            (lower,higher) = team_hsv[team_color]
        self.hsv_lower = lower
        self.hsv_higher = higher
        self.min_bar_area = min_bar_area
        self.max_bar_area = max_bar_area
        self.cluster_dist = cluster_dist

    def get_mask(self,img):
        hsv = cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
        """注:这里可以用多个hsv的值来检测"""
        out = cv2.inRange(hsv,np.array(self.lower,np.uint8),np.array(self.higher,np.uint8))
        kernel = np.ones((3,3),np.uint8)
        out = cv2.morphologyEx(out,cv2.MORPH_OPEN,kernel)
        return out

    def get_bars(self,img):
        mask = self.mask(img)
        count,_,stats,centroids = cv2.connectedComponentsWithStats(mask,8)
        bars = []
        for i in range(1,count):
            x,y,w,h,area = (int(k) for k in stats[i])
            if area >= self.max_bar_area or area <= self.min_bar_area:
                continue
            """这里不确定的话可以通过其他东西来接着判断"""
            bar = Bar(centroids[i][0],centroids[i][1],area)
            bars.append(bar)
        return mask,bars

    def cluster(self,bars):
        """或许算法还能改进"""
        n = len(bars)
        parent = list(range(n))

        # 一个很简单的归属问题
        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        
        def union(a,b):
            pa,pb = find(a),find(b)
            if pa != pb:
                parent[pb] = pa

        dist2 = self.cluster_dist * self.cluster_dist
        for i in range(n):
            for j in range(i + 1,n):
                dx = bars[i].center_x - bars[j].center_x
                dy = bars[i].center_y - bars[j].center_y
                if dx * dx + dy * dy <= dist2:
                    union(i,j)

        groups = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(bars[i])
        return list(groups.values())

    def detect_process(self,img):
        mask,bars = self.get_bars(img)
        blades = []
        for group in self.cluster(bars):
            num_bars = len(group)
            """这两个判断到时候真得看情况才能知道到底用不用"""
            if num_bars < 2:
                continue
            if num_bars > 4:
                continue
            area,center_x,center_y =0.0,0.0,0.0
            for bar in group:
                area = area + bar.area
                center_x = center_x + bar.area * bar.center_x
                center_y = center_y + bar.area * bar.center_y
            center_x = center_x/area
            center_y = center_y/area
            """这些地方都不是很合理"""
            if num_bars == 2:
                state = 0
            if num_bars == 4:
                state = 1
            blade = Blade(state,center_x,center_y,num_bars,area,group)
            blades.append(blade)
        blades.sort(key=lambda d:d.state,reverse=True)
        return blades
            
def draw_blades(img,blades,r):
    out = img.copy()
    for blade in blades:
        if blade.state == 1:
            text = "target"
            color = (0, 255, 0)
        else:
            text = "over target"
            color = (0, 165, 255)
        center = (int(blade.center_x),int(blade.center_y))
        cv2.circle(out, center, r, color, 2)
        cv2.putText(out,text,center,cv2.FONT_HERSHEY_SIMPLEX,0.55, (0, 0, 0), 3, cv2.LINE_AA)
    return out



