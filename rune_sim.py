"""rune_sim.py -- 旋转中心(能量机关/风车)角度传感器仿真器

模型(与 KalmanFilter/ekf_bounded.py 完全一致)
------------------------------------------------
    d(theta)/dt = K0 - a + a*sin(w*t + l),        K0 = 2.09
    theta(t)    = theta0 + (K0 - a)*t + (a/w)*(cos(l) - cos(w*t + l))

    a  in (0.78, 1.045)   正弦幅度
    w  in (1.884, 2.00)   正弦角频率 [rad/s]
    l  in [0, 2*pi)       初相
    三个量在整段数据里都是常数。

    注: 题面写法是 "asin(wt+l)+2.09-a"; 若按 arcsin 理解, w*t+l 在 1 s 内
    就会跑出 [-1, 1], 而且 2.09-a 这个偏置正好让 a=1.045 时最小角速度为 0,
    只有 a*sin(...) 才讲得通。工程里的 EKF 也是按 a*sin(...) 写的。

传感器行为
----------
* 旋转中心上均匀分布 5 个靶, 相邻间隔 72 度(2*pi/5)。
* 开局在 5 个靶里等概率随机选中一个; 此后每 0.01 s 返回一次"当前靶"的角度。
* 每次读数的时间戳带随机误差: 采样间隔 = 0.01 + N(0, sigma_t), 逐次累加,
  默认 sigma_t = 0.5 ms; 下限保护到 10% 周期(默认 1 ms), 保证时间严格递增。
* 每 3 s 换到"尚未出现过"的靶(在剩下的靶里等概率抽取), 因此 5 个靶 x 3 s
  = 15 s 内全部出现一次, 然后结束。换靶瞬间, 角度会跳变
  (新靶序号 - 旧靶序号) * 72 度。
* 角度以"垂线"为零度, 输出范围 [0, 2*pi), 叠加高斯噪声, 默认 0.5 度。

用法
----
    python rune_sim.py                                # 生成 rune_data.csv + 摘要
    python rune_sim.py --seed 3 --out data/run.csv    # 指定种子与输出
    python rune_sim.py --plot rune_data.png           # 附带 4 联幅诊断图
    python rune_sim.py --a 1.0 --w 1.95 --l 0.7       # 固定参数

    from rune_sim import simulate
    t, z, samples = simulate(seed=0)
    # z 可以直接喂给 KalmanFilter/ekf_bounded.py 的 BoundedEKF.run(t, z)。
    # 注意: 那边只建模了一个连续靶, 遇到这里每 3 s 一次的 72 度整数倍跳变会发散,
    # 用它正好可以验证"换靶检测 + 重初始化"。
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

__all__ = [
    "K0",
    "A_RANGE",
    "W_RANGE",
    "TWO_PI",
    "TARGET_COUNT",
    "SEGMENT_DURATION",
    "SAMPLE_PERIOD",
    "RuneParams",
    "NoiseConfig",
    "ScheduleConfig",
    "TargetSchedule",
    "Sample",
    "RuneSimulator",
    "simulate",
    "samples_to_arrays",
    "write_csv",
    "plot_samples",
    "main",
]

K0 = 2.09                      # 角速度常值偏置 [rad/s]
A_RANGE = (0.78, 1.045)        # a 的取值区间
W_RANGE = (1.884, 2.00)        # w 的取值区间 [rad/s]
TWO_PI = 2.0 * math.pi
TARGET_COUNT = 5               # 靶的数量
SEGMENT_DURATION = 3.0         # 每个靶停留的时间 [s]
SAMPLE_PERIOD = 0.01           # 标称采样周期 [s]


def wrap_2pi(angle: float) -> float:
    """把角度折算到 [0, 2*pi)。"""
    return float(angle % TWO_PI)


def wrap_pi(angle: float) -> float:
    """把角度折算到 (-pi, pi], 用于求残差。"""
    return float((angle + math.pi) % TWO_PI - math.pi)


# --------------------------------------------------------------------- 参数
@dataclass(frozen=True)
class RuneParams:
    """旋转中心的物理参数。三个量都是定值。"""

    a: float = 0.93
    w: float = 1.95
    l: float = 0.70
    phi0: float = 0.0          # t = 0 时旋转中心相对"垂线"的角度 [rad]

    def __post_init__(self) -> None:
        if self.w <= 0.0:
            raise ValueError(f"w 必须为正, 收到 {self.w}")
        if not (A_RANGE[0] <= self.a <= A_RANGE[1]):
            warnings.warn(
                f"a={self.a} 超出典型区间 {A_RANGE}, 数据可能不代表题设工况",
                RuntimeWarning, stacklevel=2)
        if not (W_RANGE[0] <= self.w <= W_RANGE[1]):
            warnings.warn(
                f"w={self.w} 超出典型区间 {W_RANGE}, 数据可能不代表题设工况",
                RuntimeWarning, stacklevel=2)
        if self.rate_min() < -1e-9:
            warnings.warn(
                "该参数组合下角速度会出现负值(旋转反向), 与题设不符",
                RuntimeWarning, stacklevel=2)

    # -- 解析式 --------------------------------------------------------
    def rate(self, t: float) -> float:
        """角速度 omega(t) = K0 - a + a*sin(w*t + l) [rad/s]。"""
        return (K0 - self.a) + self.a * math.sin(self.w * t + self.l)

    def center_angle(self, t: float) -> float:
        """旋转中心角度的解析积分(不取模, 随时间单调累积)。"""
        t = float(t)
        base = self.phi0 + (K0 - self.a) * t
        if abs(self.w) < 1e-12:
            return base
        return base + (self.a / self.w) * (
            math.cos(self.l) - math.cos(self.w * t + self.l))

    def angle_at(self, t: float) -> float:
        """旋转中心角度, 折算到 [0, 2*pi)。"""
        return wrap_2pi(self.center_angle(t))

    def angle_delta(self, t0: float, t1: float) -> float:
        """[t0, t1] 内转过的角度(带符号)。"""
        return self.center_angle(t1) - self.center_angle(t0)

    # -- 派生量 --------------------------------------------------------
    def rate_min(self) -> float:
        return K0 - self.a - self.a

    def rate_max(self) -> float:
        return K0 - self.a + self.a

    @property
    def period(self) -> float:
        """正弦分量的周期 [s]。"""
        return TWO_PI / self.w


@dataclass(frozen=True)
class NoiseConfig:
    """传感器误差模型。"""

    angle_std_deg: float = 0.5      # 角度噪声标准差 [deg], 0 表示无噪声
    jitter_std_s: float = 0.0005    # 采样间隔抖动标准差 [s], 0 表示理想 10 ms
    jitter_clip_sigma: float = 0.0  # >0 时把抖动截断在 ±k*sigma, 0 表示不截断

    @property
    def angle_std_rad(self) -> float:
        return math.radians(self.angle_std_deg)


@dataclass(frozen=True)
class ScheduleConfig:
    """换靶策略。"""

    target_count: int = TARGET_COUNT
    segment_duration: float = SEGMENT_DURATION

    def __post_init__(self) -> None:
        if self.target_count < 2:
            raise ValueError("target_count 至少为 2")
        if self.segment_duration <= 0.0:
            raise ValueError("segment_duration 必须为正")

    @property
    def cycle_duration(self) -> float:
        """一轮(所有靶都出现一次)的时长 [s]。"""
        return self.target_count * self.segment_duration


# --------------------------------------------------------------- 换靶时序
class TargetSchedule:
    """换靶次序: 每一轮是 target_count 个靶的一个随机排列, 轮内不重复。

    第 k 轮(0 起)的排列由同一随机源抽出, 因此给定 seed 完全可复现。
    """

    def __init__(self, cfg: Optional[ScheduleConfig] = None,
                 rng: Optional[np.random.Generator] = None) -> None:
        self.cfg = cfg or ScheduleConfig()
        self.rng = rng if rng is not None else np.random.default_rng()
        self._orders: List[np.ndarray] = []

    def order(self, round_index: int) -> np.ndarray:
        """第 round_index 轮的靶序列(必要时惰性生成)。"""
        if round_index < 0:
            round_index = 0
        while len(self._orders) <= round_index:
            self._orders.append(self.rng.permutation(self.cfg.target_count))
        return self._orders[round_index]

    def locate(self, t: float) -> Tuple[int, int, int]:
        """t 时刻处于 (第几轮, 第几段, 哪个靶)。"""
        t = max(0.0, float(t))
        cycle = self.cfg.cycle_duration
        rnd = int(t // cycle)
        rem = t - rnd * cycle
        seg = int(rem // self.cfg.segment_duration)
        if seg >= self.cfg.target_count:      # 浮点边界保护
            seg = self.cfg.target_count - 1
        return rnd, seg, int(self.order(rnd)[seg])


# ------------------------------------------------------------------ 采样
@dataclass(frozen=True)
class Sample:
    """一次读数: 时间 + 角度(+ 便于校验的真值与标签)。"""

    t: float            # 读取时刻 [s], 相对数据起点
    angle: float        # 返回的角度 [rad], 含噪声, [0, 2*pi)
    angle_true: float   # 同一时刻的真值(无噪声) [rad], [0, 2*pi)
    target: int         # 当前靶序号 0..4
    seg: int            # 当前段序号 0..4
    round_index: int = 0  # 第几轮(0 表示首个 15 s)

    def as_row(self) -> Tuple[float, float, float, int, int, int]:
        return (self.t, self.angle, self.angle_true,
                self.target, self.seg, self.round_index)


class RuneSimulator:
    """返回 (角度, 读取时间) 的仿真器。

    典型用法::

        sim = RuneSimulator(seed=0)
        for s in sim.iter_samples():      # 流式, 适合在线算法/ROS 回调
            print(s.t, s.angle)

        samples = sim.generate()          # 一次算完, 15 s / 约 1500 点
        arr = samples_to_arrays(samples)
        t, z = arr["t"], arr["angle"]
    """

    def __init__(self, params: Optional[RuneParams] = None,
                 noise: Optional[NoiseConfig] = None,
                 schedule: Optional[ScheduleConfig] = None, *,
                 seed: Optional[int] = None,
                 rng: Optional[np.random.Generator] = None) -> None:
        self.params = params or RuneParams()
        self.noise = noise or NoiseConfig()
        if rng is not None:
            self.rng = rng
        else:
            self.rng = np.random.default_rng(seed)
        self.schedule = TargetSchedule(schedule, rng=self.rng)

    # -- 基本属性 ------------------------------------------------------
    @property
    def target_count(self) -> int:
        return self.schedule.cfg.target_count

    @property
    def segment_duration(self) -> float:
        return self.schedule.cfg.segment_duration

    @property
    def total_duration(self) -> float:
        return self.schedule.cfg.cycle_duration

    def target_offset(self, target: int) -> float:
        """靶相对旋转中心的固定角度偏置。"""
        return target * (TWO_PI / self.target_count)

    # -- 单次读数 ------------------------------------------------------
    def truth(self, t: float) -> Sample:
        """t 时刻的无噪真值(不消耗随机数)。"""
        rnd, seg, target = self.schedule.locate(t)
        angle = wrap_2pi(self.params.center_angle(t) + self.target_offset(target))
        return Sample(float(t), angle, angle, target, seg, rnd)

    def sample_at(self, t: float) -> Sample:
        """t 时刻的一次读数: 真值 + 角度噪声。"""
        rnd, seg, target = self.schedule.locate(t)
        angle_true = wrap_2pi(
            self.params.center_angle(t) + self.target_offset(target))
        sigma = self.noise.angle_std_rad
        if sigma > 0.0:
            angle = wrap_2pi(angle_true + float(self.rng.normal(0.0, sigma)))
        else:
            angle = angle_true
        return Sample(float(t), angle, angle_true, target, seg, rnd)

    def read(self, t: float) -> Tuple[float, float]:
        """最简接口: 返回 (角度 [rad], 读取时间 [s])。"""
        s = self.sample_at(t)
        return s.angle, s.t

    # -- 序列 ----------------------------------------------------------
    def iter_samples(self, duration: Optional[float] = None, *,
                     period: float = SAMPLE_PERIOD,
                     jitter_std: Optional[float] = None,
                     jitter: bool = True) -> Iterator[Sample]:
        """按带抖动的 10 ms 节拍逐点产出读数。

        duration 缺省为一整轮(5 x 3 s = 15 s); 给得更长会自动开启下一轮,
        下一轮重新抽一个排列(仍保证轮内不重复)。
        """
        period = float(period)
        if period <= 0.0:
            raise ValueError(f"period 必须为正, 收到 {period}")
        sigma = self.noise.jitter_std_s if jitter_std is None else float(jitter_std)
        span = self.total_duration if duration is None else float(duration)
        if span <= 0.0:
            return
        clip = max(0.0, float(self.noise.jitter_clip_sigma))
        floor = 0.1 * period        # 保证时间戳严格递增, 也挡住极端离群值

        t = 0.0
        while t < span:
            yield self.sample_at(t)
            dt = period
            if jitter and sigma > 0.0:
                delta = float(self.rng.normal(0.0, sigma))
                if clip > 0.0:
                    delta = float(np.clip(delta, -clip * sigma, clip * sigma))
                dt += delta
            t += max(dt, floor)

    def generate(self, duration: Optional[float] = None, *,
                 period: float = SAMPLE_PERIOD,
                 jitter_std: Optional[float] = None,
                 jitter: bool = True) -> List[Sample]:
        """一次算完, 返回读数的列表。"""
        return list(self.iter_samples(duration, period=period,
                                      jitter_std=jitter_std, jitter=jitter))


# ------------------------------------------------------------------ 工具
_COLUMNS = ("t", "angle", "angle_true", "target", "seg", "round")


def samples_to_arrays(samples: List[Sample]) -> Dict[str, np.ndarray]:
    """列表 -> 列式 numpy 数组(便于画图 / 喂 EKF)。"""
    if not samples:
        raise ValueError("没有采样点")
    return {
        "t": np.array([s.t for s in samples], dtype=float),
        "angle": np.array([s.angle for s in samples], dtype=float),
        "angle_true": np.array([s.angle_true for s in samples], dtype=float),
        "target": np.array([s.target for s in samples], dtype=np.int32),
        "seg": np.array([s.seg for s in samples], dtype=np.int32),
        "round": np.array([s.round_index for s in samples], dtype=np.int32),
    }


def simulate(a: float = 0.93, w: float = 1.95, l: float = 0.70,
             phi0: float = 0.0, seed: Optional[int] = 0,
             duration: Optional[float] = None,
             angle_std_deg: float = 0.5,
             jitter_std_s: float = 0.0005,
             period: float = SAMPLE_PERIOD,
             target_count: int = TARGET_COUNT,
             segment_duration: float = SEGMENT_DURATION,
             ) -> Tuple[np.ndarray, np.ndarray, List[Sample]]:
    """一行式接口: 返回 (t, angle, samples)。

    与 KalmanFilter/ekf_bounded.simulate 的返回形式对齐, 只是这里多了换靶,
    可以直接 BoundedEKF().run(t, z) 验证换靶后能否把参数 a/w/l 追回来。
    """
    sim = RuneSimulator(
        RuneParams(a=a, w=w, l=l, phi0=phi0),
        NoiseConfig(angle_std_deg=angle_std_deg, jitter_std_s=jitter_std_s),
        ScheduleConfig(target_count=target_count,
                       segment_duration=segment_duration),
        seed=seed)
    samples = sim.generate(duration, period=period)
    arr = samples_to_arrays(samples)
    return arr["t"], arr["angle"], samples


def write_csv(samples: List[Sample], path: str, *,
              epoch: Optional[float] = None,
              float_fmt: str = "%.6f") -> str:
    """写 CSV。epoch 给出时额外追加一列绝对时间戳(ISO-8601, UTC)。"""
    if not samples:
        raise ValueError("没有采样点")
    path = os.path.abspath(path)
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    header = list(_COLUMNS) + (["timestamp"] if epoch is not None else [])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for s in samples:
            row = [float_fmt % s.t, float_fmt % s.angle, float_fmt % s.angle_true,
                   s.target, s.seg, s.round_index]
            if epoch is not None:
                row.append(datetime.fromtimestamp(epoch + s.t, tz=timezone.utc)
                           .isoformat(timespec="milliseconds"))
            writer.writerow(row)
    return path


def plot_samples(samples: List[Sample], path: str, *, show: bool = False,
                 params: Optional[RuneParams] = None, dpi: int = 140) -> str:
    """四联幅诊断图: 角度 / 残差 / 采样间隔 / 角速度。"""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arr = samples_to_arrays(samples)
    t = arr["t"]
    z, zt = arr["angle"], arr["angle_true"]
    err = np.degrees(np.arctan2(np.sin(z - zt), np.cos(z - zt)))
    dt_ms = np.diff(t) * 1e3

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.5), dpi=dpi)
    ax = axes[0, 0]
    # 真值在 2*pi 回绕处断开, 避免画出竖直长线
    zt_broken = zt.astype(float).copy()
    zt_broken[1:] = np.where(np.abs(np.diff(zt)) > math.pi, np.nan, zt[1:])
    ax.plot(t, zt_broken, lw=0.8, color="0.55", zorder=2, label="true")
    sc = ax.scatter(t, z, c=arr["target"], cmap="tab10", vmin=-0.5, vmax=4.5,
                    s=3.0, alpha=0.85, zorder=3, label="measured")
    for k in range(1, int(t.max() // SEGMENT_DURATION) + 1):
        ax.axvline(k * SEGMENT_DURATION, color="0.55", ls="--", lw=0.8)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("angle [rad]")
    ax.set_ylim(0.0, TWO_PI)
    ax.set_title("returned angle (color = target; slope changes every 3 s)")
    cbar = fig.colorbar(sc, ax=ax, ticks=range(5), pad=0.01)
    cbar.set_label("target", fontsize=8)
    cbar.ax.tick_params(labelsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(t, err, ".", ms=1.8, color="tab:purple")
    ax.axhline(0.0, color="0.5", lw=0.7)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("angle error [deg]")
    ax.set_title(f"angle noise  std = {err.std():.3f} deg")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.hist(dt_ms, bins=40, color="tab:green", alpha=0.85)
    ax.set_xlabel("sample interval [ms]")
    ax.set_ylabel("count")
    ax.set_title(f"dt  mean = {dt_ms.mean():.4f} ms  std = {dt_ms.std():.4f} ms")
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    if params is not None:
        rate = (K0 - params.a) + params.a * np.sin(params.w * t + params.l)
        ax.plot(t, rate, lw=1.2, color="tab:orange",
                label="omega(t) = K0 - a + a*sin(w t + l)")
        ax.legend(loc="lower right", fontsize=8)
        ax.set_title(f"angular rate  {params.rate_min():.3f}"
                     f" .. {params.rate_max():.3f} rad/s")
    else:
        rate = np.gradient(zt, t)     # 换靶处会出现尖峰, 属正常现象
        ax.plot(t, rate, lw=0.9, color="tab:orange",
                label="d(angle)/dt from data")
        ax.legend(loc="lower right", fontsize=8)
        ax.set_title("angular rate (spikes are target switches)")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("rate [rad/s]")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    path = os.path.abspath(path)
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return path


# -------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="旋转中心(能量机关)角度读数仿真: 生成 [0,2*pi) 角度 + 读取时间",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--a", type=float, default=0.93,
                   help="正弦幅度 a, 典型 (0.78, 1.045)")
    p.add_argument("--w", type=float, default=1.95,
                   help="正弦角频率 w [rad/s], 典型 (1.884, 2.00)")
    p.add_argument("--l", type=float, default=0.70,
                   help="初相 l [rad], 0..2*pi")
    p.add_argument("--phi0", type=float, default=0.0,
                   help="t=0 时旋转中心相对垂线的角度 [rad]")
    p.add_argument("--seed", type=int, default=0, help="随机种子, 用于复现")
    p.add_argument("--duration", type=float, default=None,
                   help="总时长 [s], 缺省为一整轮(5 x 3 s)")
    p.add_argument("--period", type=float, default=SAMPLE_PERIOD,
                   help="标称采样周期 [s]")
    p.add_argument("--jitter-std", type=float, default=0.0005,
                   help="采样间隔抖动标准差 [s], 0 表示理想等间隔")
    p.add_argument("--angle-noise-deg", type=float, default=0.5,
                   help="角度噪声标准差 [deg], 0 表示无噪声")
    p.add_argument("--out", default="rune_data.csv", help="CSV 输出路径")
    p.add_argument("--npz", default=None,
                   help="另外保存 npz 数组(t/angle/angle_true/target/seg/round)")
    p.add_argument("--plot", default=None, help="诊断图输出路径(.png)")
    p.add_argument("--epoch", type=float, default=None,
                   help="起始绝对时间(unix 秒); 给出时 CSV 追加 timestamp 列")
    p.add_argument("--quiet", action="store_true", help="不打印摘要")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        params = RuneParams(a=args.a, w=args.w, l=args.l, phi0=args.phi0)
    except ValueError as exc:
        print(f"参数错误: {exc}")
        return 2

    noise = NoiseConfig(angle_std_deg=args.angle_noise_deg,
                        jitter_std_s=args.jitter_std)
    sim = RuneSimulator(params, noise, ScheduleConfig(), seed=args.seed)
    samples = sim.generate(args.duration, period=args.period)
    if not samples:
        print("没有生成任何采样点")
        return 1

    csv_path = write_csv(samples, args.out, epoch=args.epoch,
                         float_fmt="%.6f")
    arr = samples_to_arrays(samples)
    t = arr["t"]
    dt_ms = np.diff(t) * 1e3
    err = np.degrees(np.arctan2(np.sin(arr["angle"] - arr["angle_true"]),
                                np.cos(arr["angle"] - arr["angle_true"])))

    if not args.quiet:
        order = list(map(int, sim.schedule.order(0)))
        print("rune_sim")
        print(f"  a={params.a:.4f}  w={params.w:.4f} rad/s  l={params.l:.4f} rad"
              f"  phi0={params.phi0:.4f} rad")
        print(f"  rate = {params.rate_min():.4f} .. {params.rate_max():.4f} rad/s"
              f"   (omega = {K0} - a + a*sin(w*t + l))")
        print(f"  targets={sim.target_count}  segment={sim.segment_duration:.1f} s"
              f"  period={args.period * 1e3:.2f} ms"
              f"  jitter={args.jitter_std * 1e3:.3f} ms")
        print(f"  samples={len(samples)}  span={t[-1] - t[0]:.4f} s"
              f"  t[0]={t[0]:.4f}  t[-1]={t[-1]:.4f}")
        print(f"  target order (round 0) = {order}")
        print(f"  dt  mean={dt_ms.mean():.4f} ms  std={dt_ms.std():.4f} ms"
              f"  min={dt_ms.min():.4f}  max={dt_ms.max():.4f}")
        print(f"  angle noise  std={err.std():.4f} deg  (target"
              f" {args.angle_noise_deg:.2f} deg)")
        print(f"  csv -> {csv_path}")

    if args.npz:
        np.savez(os.path.abspath(args.npz), **arr)
        if not args.quiet:
            print(f"  npz -> {os.path.abspath(args.npz)}")

    if args.plot:
        png = plot_samples(samples, args.plot, params=params)
        if not args.quiet:
            print(f"  png -> {png}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
