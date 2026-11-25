"""demo_stream.py -- 用流式接口读旋转中心角度(最小示例)

每个 for 循环体拿到的就是"一次读数", 与 CSV 的一行一一对应;
迭代器自己在 5 个靶都出现过之后结束, 不用关心总量。

运行:  python demo_stream.py
"""

import rune_sim as rs

sim = rs.RuneSimulator(seed=0)          # 参数/噪声用默认, 种子固定即可复现

print("     t[s]   angle[rad]  target")
for s in sim.iter_samples():            # 每 0.01 s 一条, 共约 1500 条
    print(f"{s.t:9.4f}  {s.angle:10.4f}  {s.target:6d}")
