"""Connect the cache measured on reset to the controller inputs actually presented to the solver."""
from pathlib import Path
import json,sys
from reset_note import COMPS,TAGS


def render(src):
    a=json.loads((src/'entry120formal.json').read_bytes())
    m=a['proof']
    b=json.loads((src/'reset120formal.json').read_bytes())['proof']
    for k in ['phase','n','eval','model','pipeline','ease','design','backend_mode','shape']:
        assert m[k]==b[k],k
    assert m['phase']=='formal' and m['n']==200
    p=a['pairs']
    v=a['values']
    assert len(p)==7 and len(v)==5 and all(w['n']==102400 for w in p.values())
    a1=p['01']
    e=max(x['max_error'] for x in v.values())
    total=sum(x['far'] for x in v.values())
    print(f"""# 复位后留下的关节目标，第一步真的会用到吗

同一起点、同一条测试指令，只把复位前的准备动作从原指令换成七个手臂关节零指令。102,400 对里，刚复位后有 {a1['stale']:,} 对的关节目标不同。第一条测试指令处理后，这些对照里还有 {a1['still']:,} 对在下述四项中有差异。后者在第一次物理求解前读取。

## 同一条指令，三个时点

1. 准备步后显式复位。复位把机械臂关节放回指定位置，同时读回上轮留下的关节目标。
2. 输入已保存的测试动作。七个臂关节的目标等于当前位置加动作增量，前六维乘 0.02，第七维乘 0.2。夹爪两指由第八维是否小于零决定闭合或打开。
3. 每个 40 毫秒动作有四次执行器计算。只在第一次计算后、求解前读取关节目标及传给求解器的三个数组。共检查 512,000 条测试指令，记录的关节目标与按上式重算值相差超过百万分之一的有 {total:,} 次，最大差 {e:.4g}。

与复位检查用的初态、准备动作、测试指令和次序一致。两轮诊断在不同进程中运行。以下均为本次进程内比较，未拼接两次的力读数。

## 各阶段有差异的对数

每行都按同一道同一初态配对，分母 102,400。同一对可能在多列出现。末列表示下发的四项记录全相同，首步超过 50 牛的判定仍有差异。

| 比较 | 复位后目标 | 新目标 | 控制位置 | 控制速度 | 关节力 | 超力翻转 | 四项相同仍翻转 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    for k,t in COMPS:
        r=p[k]
        after=r['after']
        assert r['still']<=min(r['stale'],r['any'])
        assert r['flip_equal']<=r['flip']<=r['n']
        vals=[r['stale']]+[after[z] for z in ('position','joint_target_q','joint_target_qd','joint_f')]+[r['flip'],r['flip_equal']]
        print('| '+t+' | '+' | '.join(f'{i:,}' for i in vals)+' |')
    print("""
## 哪些记录本身就是零

下表分别数四个数组至少有一项非零的场景数。一列如果始终是零，它只能说明这个入口相同，不能说明零件实际没有受到力。关节控制量和判定失败的装配接触力是不同的读数。

| 前序和复位 | 关节目标 | 控制位置 | 控制速度 | 关节力 |
|---|---:|---:|---:|---:|""")
    for i,t in enumerate(TAGS):
        w=v[str(i)]
        assert w['n']==102400
        print('| '+t+' | '+' | '.join(f"{w['inputs'][k]['nonzero']:,}" for k in
                                     ('position','joint_target_q','joint_target_qd','joint_f'))+' |')
    print("""
本检查能判断复位后看到的旧值是否仍出现在第一批控制输入中。尚未检查求解器全部内部状态，前一步还可能影响接触求解和其他并行场景。这里不改模型、不改评分，也不把超力翻转计作模拟器故障。

代码位置为 NISTActionsCfg、RelativeJointPositionAction.apply_actions、BinaryJointPositionAction.process_actions 及 NewtonBackend 的 _before_actuators 与 _after_actuators。只读记录与复算见 target_trace.py、entry_probe.py、entry_review.py 和 entry120formal.json。""")


if __name__=='__main__':
    render(Path(sys.argv[1]))
