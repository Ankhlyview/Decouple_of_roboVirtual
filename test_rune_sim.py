"""test_rune_sim.py -- rune_sim 的自检脚本

直接运行:  python test_rune_sim.py
也兼容 pytest:  pytest -q test_rune_sim.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rune_sim as rs

PASS: list[str] = []


def _check(name: str, cond: bool, detail: str = "") -> None:
    if not cond:
        raise AssertionError(f"{name} 失败  {detail}")
    PASS.append(name)


def test_parse_derivative() -> None:
    """解析角度对时间求导必须等于给定的角速度。"""
    p = rs.RuneParams(a=1.01, w=1.92, l=1.1, phi0=0.3)
    h = 1e-6
    worst = 0.0
    for t in np.linspace(0.0, 20.0, 401):
        fd = (p.center_angle(t + h) - p.center_angle(t - h)) / (2.0 * h)
        worst = max(worst, abs(fd - p.rate(t)))
    _check("parse_derivative", worst < 1e-6, f"max|dtheta/dt - omega| = {worst:.3e}")


def test_rate_nonnegative() -> None:
    """a 取上界 1.045 时, 角速度最小值恰好为 0, 不会反向。"""
    p = rs.RuneParams(a=1.045, w=1.884, l=0.0, phi0=0.0)
    ts = np.linspace(0.0, 30.0, 30001)
    lo = min(p.rate(float(t)) for t in ts)
    _check("rate_nonnegative", lo > -1e-9, f"min omega = {lo:.3e}")


def test_initial_phase() -> None:
    p = rs.RuneParams(a=0.9, w=1.9, l=0.4, phi0=1.234)
    _check("initial_phase", abs(p.center_angle(0.0) - 1.234) < 1e-12)


def test_target_sequence() -> None:
    """一轮内 5 个靶各出现一次, 每段严格 3 s。"""
    sim = rs.RuneSimulator(seed=3)
    samples = sim.generate()
    targets = [s.target for s in samples]

    _check("target_count_is_5", len(set(targets)) == 5, f"实际 {sorted(set(targets))}")
    for seg in range(5):
        seg_targets = {s.target for s in samples if s.seg == seg}
        _check(f"seg{seg}_unique", len(seg_targets) == 1, f"{seg_targets}")
        lo = seg * 3.0
        hi = (seg + 1) * 3.0
        ts = [s.t for s in samples if s.seg == seg]
        _check(f"seg{seg}_window", min(ts) >= lo - 1e-9 and max(ts) < hi,
               f"[{min(ts):.4f}, {max(ts):.4f}] vs [{lo}, {hi})")
    _check("target_permutation", len(set(targets)) == 5)


def test_switch_jumps() -> None:
    """换靶处的跳变必须是 72 度的整数倍(扣掉连续转动部分)。"""
    sim = rs.RuneSimulator(seed=1)
    step = rs.TWO_PI / 5.0
    d = 1e-4
    for k in range(1, 5):
        tb = k * 3.0
        before = sim.truth(tb - d)
        after = sim.truth(tb + d)
        _check(f"switch{k}_target_changed", before.target != after.target)
        diff = (after.angle_true - before.angle_true) - sim.params.rate(tb) * (2.0 * d)
        rem = diff % step
        err = min(rem, step - rem)
        _check(f"switch{k}_is_72deg_multiple", err < 1e-6, f"residual = {err:.3e} rad")


def test_sampling_statistics() -> None:
    """10 ms 节拍 + 抖动: 点数、均值、标准差都要对得上。"""
    sim = rs.RuneSimulator(seed=0)
    samples = sim.generate()
    t = np.array([s.t for s in samples])
    dt = np.diff(t)

    _check("sample_count", 1480 <= len(samples) <= 1520, f"n = {len(samples)}")
    _check("time_strictly_increasing", bool(np.all(dt > 0.0)))
    _check("duration_about_15s", 14.9 < t[-1] < 15.0, f"t[-1] = {t[-1]:.4f}")
    _check("dt_mean", abs(dt.mean() - 0.01) < 1e-4, f"mean = {dt.mean():.6f}")
    _check("dt_std", abs(dt.std() - 0.0005) < 0.00015, f"std = {dt.std():.6f}")
    _check("dt_bounds", dt.min() > 0.005 and dt.max() < 0.015,
           f"[{dt.min():.6f}, {dt.max():.6f}]")


def test_angle_output() -> None:
    """角度必须落在 [0, 2*pi), 噪声量级与设定一致。"""
    sim = rs.RuneSimulator(seed=5)
    samples = sim.generate()
    z = np.array([s.angle for s in samples])
    zt = np.array([s.angle_true for s in samples])
    _check("angle_in_range", bool(np.all(z >= 0.0) and np.all(z < rs.TWO_PI)))
    err = np.degrees(np.arctan2(np.sin(z - zt), np.cos(z - zt)))
    _check("angle_noise_std", abs(err.std() - 0.5) < 0.08, f"std = {err.std():.4f} deg")


def test_noiseless_mode() -> None:
    """"零噪声" 时读数必须精确等于真值, 方便当作理想数据源。"""
    sim = rs.RuneSimulator(rs.RuneParams(), rs.NoiseConfig(0.0, 0.0), seed=0)
    samples = sim.generate()
    z = np.array([s.angle for s in samples])
    zt = np.array([s.angle_true for s in samples])
    _check("noiseless_exact", float(np.max(np.abs(z - zt))) == 0.0)


def test_determinism() -> None:
    a1 = rs.RuneSimulator(seed=7).generate()
    a2 = rs.RuneSimulator(seed=7).generate()
    b1 = rs.RuneSimulator(seed=8).generate()
    same = all((x.t, x.angle, x.target) == (y.t, y.angle, y.target)
               for x, y in zip(a1, a2))
    diff = any((x.angle, x.target) != (y.angle, y.target) for x, y in zip(a1, b1))
    _check("determinism_same_seed", same)
    _check("determinism_other_seed", diff)


def test_schedule_locate() -> None:
    """locate 在切换边界上的归属: t = 3k 归入下一段。"""
    sch = rs.TargetSchedule(rs.ScheduleConfig(), rng=np.random.default_rng(0))
    _check("locate_t0", sch.locate(0.0)[1:] == (0, int(sch.order(0)[0])))
    _check("locate_t3", sch.locate(3.0)[1] == 1)
    _check("locate_t2999", sch.locate(2.999)[1] == 0)
    _check("locate_next_round", sch.locate(15.0)[0] == 1)


def test_simulate_helper() -> None:
    t, z, samples = rs.simulate(seed=2, duration=3.0)
    _check("simulate_shapes", t.shape == z.shape == (len(samples),))
    _check("simulate_unique_target_one_seg", len({s.target for s in samples}) == 1)


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"[FAIL] {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[ERROR] {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(PASS)} checks passed, {failed} test(s) failed, "
          f"{len(tests) - failed} test(s) ok")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
