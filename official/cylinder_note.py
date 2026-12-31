"""Produce an auditable comparison of full no-arm controls for R12."""
from pathlib import Path
import sys,json

NAMES={'raised_open':'抬离开爪','raised_close':'抬离合爪','saved_open':'原位开爪',
       'saved_close':'原位合爪','policy':'模型操作'}


def mid(x):
    return '无' if not x else f'{x[1]:.2f}'


def count(x):
    return '无' if not x else f'{x[0]:.0f}–{x[2]:.0f}'


def note(root):
    d=json.loads((root/'cylinder120formal.json').read_bytes())
    r=d['rows']
    assert d['proof']['phase']=='formal' and set(r)==set(NAMES)
    for v in r.values():
        assert v['n']==sum(v['counts'])==512
        assert v['negative']<=v['flags'][3] and v['small']<=v['within']<=v['clock']
        assert v['over20']<=v['first25']
    a,b=r['raised_open'],r['raised_close']
    w=r['policy']
    print(f"""# 圆杆 R12 在手臂抬离后怎样移动

原先未找到成功先例的 37 次失败中，另 36 次已做了专项复查。剩下的 F179 是这个圆杆起点在十万轮动态重开组、六成噪声下的一次失败，原件第 168 步越界。后续补录在第 202 步越界，另换一份噪声重复两次，一次超时、一次越界。

复查时，把机械臂放在远处，七个手臂关节维持零指令。开爪时有 {a['negative']}/512 次越过 x 下界，合爪时有 {b['negative']}/512 次。两组中，夹爪中心和标称抓取点最接近时仍相距 {min(a['gap'][0],b['gap'][0]):.1f} 毫米。保持原姿态让模型操作，512 次中有 {w['counts'][0]} 次成功。

## 完整回合对照

每行把同一处起点放到圆杆任务的 512 个仿真道上，每道只取第一局。原位和抬离只改变手臂姿态。抬离对照不调用策略。模型组仍用原来的 15 秒时限、动作限幅和六成噪声。数值来自新增对照，不替换旧评测。

| 条件 | 成功 | 超力 | 越界 | 关节超速 | 纯超时 | 越过 x 下界 | 越过 x 下界的步号范围 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    for k,label in NAMES.items():
        z=r[k]
        print(f"| {label} | "+' | '.join(map(str,z['counts']))+f" | {z['negative']} | {count(z['cross_tick'])} |")
    print(f"""
起点根节点离桌面约 95 毫米，原存档中工件初始速度、角速度均为零。越过 x 下界指根节点的 x 坐标小于零。桌面沿这个方向还延伸约 282 毫米，越过任务线和跌下桌面要分开看。

## 过了前 24 步，工件还动不动

负 x 位移取第 25 步的横坐标减去终止时的横坐标。距离是从起点到终止的夹爪中心与抓取点距离最小值，不能替代每个指垫的碰撞记录。

| 条件 | 活到第 25 步 | 向负 x 再移至少 20 毫米 | 负 x 位移中位数（毫米） | 最近距离中位数（毫米） | 最近距离大于 150 毫米 |
|---|---:|---:|---:|---:|---:|""")
    for k,label in NAMES.items():
        z=r[k]
        print(f"| {label} | {z['first25']} | {z['over20']} | {mid(z['travel'])} | {mid(z['gap'])} | {z['far']} |")
    print("""
## 平移和转动是否相符

以半径 4 毫米近似，若圆杆底部接触点不滑动，质心水平速度应接近 (4ωᵧ, −4ωₓ) 毫米每秒。这里用第 25–100 步中质心高度为 3.5–4.5 毫米、水平速率至少 1 毫米每秒的读数。两种速度的差取向量长度，末列再除以该帧水平速率。每帧等权，长轨迹可能包含更多读数。

| 条件 | 入选帧／窗口总帧 | 涉及道数 | 水平速率中位数（毫米每秒） | 速度差中位数（毫米每秒） | 相对差中位数 |
|---|---:|---:|---:|---:|---:|""")
    for k,label in NAMES.items():
        z=r[k]
        val=f"{100*z['frac'][1]:.2f}%" if z['frac'] else '无'
        print(f"| {label} | {z['within']:,} / {z['clock']:,} | {z['lanes']} | {mid(z['speed'])} | {mid(z['slip'])} | {val} |")
    print("""
这是对一处起点的复查。转动与平移相符也不能证明接触点完全没有滑移。手臂抬离后若工件仍会越界，只能说明该过程不必由手臂主动推动。与十几步就越界的那 23 次相比，这里策略可能有更多时间接近和抓取。缺少实物滚动阻力与接触点测量，不能据此将这次失败判给仿真器或从训练库剔除。""")


if __name__=='__main__':
    note(Path(sys.argv[1]))
