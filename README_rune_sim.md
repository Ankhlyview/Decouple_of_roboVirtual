# rune_sim —— 旋转中心角度读数仿真

`rune_sim.py` 生成"旋转中心 + 5 个均匀分布的靶"的**角度读数**与**读取时间**，
用来给视觉/滤波算法（例如 `KalmanFilter/ekf_bounded.py`）造测试数据。

## 1. 模型

角速度与角度（与 `KalmanFilter/ekf_bounded.py` 中的 EKF 完全一致）：

```
omega(t) = 2.09 - a + a*sin(w*t + l)
theta(t) = theta0 + (2.09 - a)*t + (a/w)*(cos(l) - cos(w*t + l))
```

```
a in (0.78, 1.045)    正弦幅度
w in (1.884, 2.00)    正弦角频率 [rad/s]
l in [0, 2*pi)        初相
```

三个量在整段数据里都是常数。

> 题面写的是 `asin(wt+l)+2.09-a`。若按 `arcsin` 理解，`w*t + l` 在 1 s 内就会
> 跑出 `[-1, 1]` 定义域；而 `2.09 - a` 这个偏置恰好使 `a = 1.045` 时最小角速度为
> `2.09 - 2*1.045 = 0`，只有 `a*sin(...)` 讲得通，工程里的 EKF 也是按
> `a*sin(...)` 写的。因此这里按 `a·sin` 实现。

## 2. 传感器行为

* 旋转中心上均匀分布 5 个靶，相邻间隔 `2*pi/5`（72°）。
* 开局在 5 个靶里等概率随机选中一个，之后每 **0.01 s** 返回一次当前靶的角度。
* 时间戳带随机误差：相邻采样间隔 `dt = 0.01 + N(0, sigma_t)`（默认 `sigma_t = 0.5 ms`），
  逐次累加，并保证严格递增。
* 每 **3 s** 换到一个"尚未出现过"的靶（在剩下的靶里等概率抽），所以
  5 个靶 × 3 s = **15 s** 内全部出现一次，然后结束。
* 角度以**垂线为零度**，输出 `[0, 2*pi)`，叠加高斯噪声（默认 `0.5°`）。
* 换靶瞬间角度会跳变 `(新靶序号 - 旧靶序号) * 72°`，这是数据里最有辨识度的特征，
  也是"目标 ID 切换"的判据。

## 3. 用法

```bash
# 默认参数、默认种子，生成 rune_data.csv（15 s / 约 1500 点）
python rune_sim.py

# 固定一组参数，加诊断图
python rune_sim.py --a 1.02 --w 1.96 --l 0.7 --seed 3 --plot rune_data.png

# 导出给滤波算法用的 npz
python rune_sim.py --npz rune_data.npz
```

常用参数（全部见 `python rune_sim.py -h`）：

| 参数 | 含义 | 默认 |
| --- | --- | --- |
| `--a / --w / --l` | 三个定值 | 0.93 / 1.95 / 0.70 |
| `--phi0` | t=0 时旋转中心相对垂线的角度 | 0 |
| `--seed` | 随机种子，同种子完全复现 | 0 |
| `--duration` | 总时长，缺省一整轮 15 s；更长会自动进入下一轮 | 15 |
| `--period` | 标称采样周期 | 0.01 s |
| `--jitter-std` | 采样间隔抖动标准差 | 0.0005 s |
| `--angle-noise-deg` | 角度噪声标准差 | 0.5° |
| `--out / --npz / --plot` | CSV / npz / PNG 输出 | `rune_data.csv` |
| `--epoch` | 起始 unix 时间；给出时 CSV 多一列绝对时间戳 | 无 |

## 4. 作为库使用

```python
import rune_sim as rs

# 一行式：t, angle, samples
t, z, samples = rs.simulate(a=1.0, w=1.95, l=0.7, seed=0)
print(samples[0].t, samples[0].angle, samples[0].target)

# 需要流式/在线喂数据时（生成器，不占内存）
sim = rs.RuneSimulator(rs.RuneParams(a=1.0, w=1.95, l=0.7),
                       rs.NoiseConfig(angle_std_deg=0.5, jitter_std_s=5e-4),
                       seed=0)
for s in sim.iter_samples():
    angle, t_read = s.angle, s.t        # 这就是"返回的角度和读取的时间"
    ...

# 只要单次读数
angle, t_read = sim.read(1.234)

# 无噪声（当理想数据源）
ideal = rs.RuneSimulator(noise=rs.NoiseConfig(0.0, 0.0), seed=0).generate()
```

### 接到 EKF

```python
import numpy as np
import rune_sim as rs
from KalmanFilter.ekf_bounded import BoundedEKF, wrap

t, z, samples = rs.simulate(a=0.93, w=1.95, l=0.70, seed=0)
X, P, ini = BoundedEKF().run(t, z)
```

EKF 的角度状态与这里返回的角度是同一个量（都带 2π 回绕），`z` 可以直接喂进去。
注意：`ekf_bounded.py` 是按"只有一个连续靶"建的模型，实测这份数据只会把第 0 段
（0–3 s）追得很准（中位误差约 2°），**第 1 次换靶后就会发散**（误差跳到 40–130°）。
这正是这份数据集的用途——用它去测"换靶检测 + 重初始化"：

```
seg 0: median 1.88°   max 14.6°
seg 1: median 70.0°   max 129.4°
seg 2: median 43.4°   max  61.4°
seg 3: median 80.1°   max  89.0°
seg 4: median 99.4°   max 114.8°
```

换靶在数据里的特征很明确：角度一步跳变 `(新靶序号 - 旧靶序号) * 72°`，
且此后转速（斜率）不变，可以据此判定并重置滤波器。

## 5. 输出格式（CSV）

```
t,angle,angle_true,target,seg,round
0.000000,2.512345,2.510938,2,0,0
0.010041,2.548211,2.546702,2,0,0
...
```

| 列 | 含义 |
| --- | --- |
| `t` | 读取时刻 [s]，相对数据起点，带抖动 |
| `angle` | **返回的角度** [rad]，`[0, 2π)`，含噪声 |
| `angle_true` | 同一时刻的真值（无噪声），用于校验/画残差 |
| `target` | 当前靶序号 `0..4` |
| `seg` | 当前段序号 `0..4`（第 `seg` 个 3 s） |
| `round` | 第几轮；`duration > 15 s` 时才会有第二轮的 1、2… |

## 6. 自检

```bash
python test_rune_sim.py      # 40 项检查，覆盖解析式、换靶、时序、噪声、可复现性
```

检查内容：解析角度的数值导数等于 `omega(t)`、`a` 取上界时角速度不反向、
5 个靶各出现一次且每段严格 3 s、换靶跳变是 72° 的整数倍、采样点数量/间隔均值/标准差、
角度落在 `[0, 2π)`、噪声标准差、同种子完全复现。

## 7. 文件

| 文件 | 说明 |
| --- | --- |
| `rune_sim.py` | 仿真器主体（库 + 命令行） |
| `test_rune_sim.py` | 自检脚本（`python test_rune_sim.py` 或 `pytest`） |
| `rune_data.csv` / `rune_data.npz` | 示例输出（种子 0，15 s） |
| `rune_data.png` | 示例诊断图：角度 / 残差 / 采样间隔 / 角速度 |
