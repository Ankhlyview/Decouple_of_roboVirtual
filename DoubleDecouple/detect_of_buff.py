from __future__ import annotations

import cv2
import numpy as np

team_hsv = {
    "blue": ((93, 120, 150), (117, 255, 255)),
    "red": ((0, 150, 150), (8, 255, 255)),
}


class Bar:


    def __init__(self, center_x, center_y, area):
        self.center_x = float(center_x)
        self.center_y = float(center_y)
        self.area = float(area)


class Blade:

    def __init__(self, state, center_x, center_y, num_bars, area, bars):
        self.state = int(state)
        self.center_x = float(center_x)
        self.center_y = float(center_y)
        self.num_bars = int(num_bars)
        self.area = float(area)
        self.Bars = list(bars)


class Detect:
    def __init__(self, team_color="blue", hsv=None,
                 min_bar_area=45.0, max_bar_area=1000.0, cluster_dist=85.0):
        self.color = team_color
        if hsv is None:
            if team_color not in team_hsv:
                raise ValueError(f"未知队伍颜色 {team_color}")
            hsv = team_hsv[team_color]
        lower, higher = hsv
        self.hsv_lower = np.array(lower, np.uint8)
        self.hsv_higher = np.array(higher, np.uint8)
        self.min_bar_area = float(min_bar_area)
        self.max_bar_area = float(max_bar_area)
        self.cluster_dist = float(cluster_dist)

    def get_mask(self, img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_higher)
        kernel = np.ones((3, 3), np.uint8)
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    def get_bars(self, img):
        """返回 (mask, bars)。bars 已经按面积过滤过。"""
        mask = self.get_mask(img)
        count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        bars = []
        for i in range(1, count):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < self.min_bar_area or area > self.max_bar_area:
                continue
            bars.append(Bar(centroids[i][0], centroids[i][1], area))
        return mask, bars

    # ------------------------------------------------------------ 聚类
    def cluster(self, bars):
        """并查集：距离小于 cluster_dist 的杠归为一组。"""
        n = len(bars)
        parent = list(range(n))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a, b):
            pa, pb = find(a), find(b)
            if pa != pb:
                parent[pb] = pa

        dist2 = self.cluster_dist * self.cluster_dist
        for i in range(n):
            for j in range(i + 1, n):
                dx = bars[i].center_x - bars[j].center_x
                dy = bars[i].center_y - bars[j].center_y
                if dx * dx + dy * dy <= dist2:
                    union(i, j)

        groups = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(bars[i])
        return list(groups.values())

    # ------------------------------------------------------------ 主流程
    def detect_process(self, img):
        """检测主函数"""
        if img is None:
            return []
        mask, bars = self.get_bars(img)
        blades = []
        for group in self.cluster(bars):
            num_bars = len(group)
            if num_bars < 2 or num_bars > 4:
                continue
            area = sum(b.area for b in group)
            if area <= 0.0:
                continue
            center_x = sum(b.area * b.center_x for b in group) / area
            center_y = sum(b.area * b.center_y for b in group) / area
            state = 1 if num_bars == 4 else 0
            blades.append(Blade(state, center_x, center_y, num_bars, area, group))
        blades.sort(key=lambda b: b.state, reverse=True)
        return blades


def draw_blades(img, blades, r=20):
    """展示图象"""
    out = img.copy()
    for blade in blades:
        is_target = blade.state == 1
        text = "target" if is_target else "over target"
        color = (0, 255, 0) if is_target else (0, 165, 255)
        center = (int(blade.center_x), int(blade.center_y))
        cv2.circle(out, center, r, color, 2)
        cv2.putText(out, text, center, cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 0), 3, cv2.LINE_AA)
    return out
