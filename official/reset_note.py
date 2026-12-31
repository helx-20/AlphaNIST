"""Paired prior-action and extra-reset comparisons. No episode success is imputed."""
from pathlib import Path
import json,sys

TAGS=('原指令，复位一次','零臂指令，复位一次','原指令，再试','原指令，复位两次','零臂指令，复位两次')
COMPS=[('02','同样前序重复'),('01','一次复位，换前序'),('21','一次复位，换前序（再试）'),
       ('03','原前序，再复位'),('23','原前序，再复位（再试）'),('14','零臂前序，再复位'),('34','两次复位，换前序')]


def make(src):
    x=json.loads((src/'reset120formal.json').read_bytes())
    proof=x['proof']
    e=json.loads((src/'ease120formal.json').read_bytes())['proof']
    assert proof['phase']=='formal' and proof['n']==200 and proof['ease']==e['source']
    p=x['pairs']
    v=x['teams']
    assert len(v)==5 and len(p)==7
    u=p['02']['all']
    w=p['02']['equal']
    assert all(m['all']['n']==102400 for m in p.values())
    assert all(q['n']==102400 for q in v.values())
    print(f"""# 上一条指令与复位次数，能解释首步差异吗

取五库十万轮策略六成噪声对照的 102,400 条首步指令。每次都在原仿真道，由原初态开始，先走一个准备步，再显式复位，然后执行存下的同一条测试指令。这里仅检查第一步，不能当作整局成功率。

准备步相同、各复位一次、再执行同一条指令，{u['n']:,} 对中有 {u['equal']:,} 对被检查的复位读数全部相同。这些读数相同的对照中，有 {w['position']:,} 对在测试步后相对位置相差超过 0.01 毫米，{w['loading']:,} 对装配力读数相差超过 5 牛，{w['flip']:,} 对一边超过 50 牛而另一边没有。

## 实际复位后读到什么

准备步用原先存下的首指令，或者仅将七个臂关节置零，夹爪保留。所有组的测试步都原样执行。五种安排在 40 批中轮换，每种安排在每个顺序位置都出现 8 次。准备步如果结束，仿真器可能自动重开，所以“复位一次”和“复位两次”只数我们额外调用的显式复位。

| 准备步和显式复位 | 准备步结束 | 求解器加速度缓存非零 | 动作缓存非零 | 关节目标与当前位置不同 | 测试步超力 |
|---|---:|---:|---:|---:|---:|""")
    for i,t in enumerate(TAGS):
        z=v[str(i)]
        print(f"| {t} | {z['prior']:,} | {z['warm']:,} | {z['nonzero']:,} | {z['target_mismatch']:,} | {z['counts'][2]:,} |")
    print("""
关节目标取自动作驱动器的复位后读数，动作缓存取动作管理器。这里比较两者在执行测试指令之前的值。即使复位后带有上一条指令的痕迹，新指令仍可能在仿真器计算力之前将其覆盖。

## 同一初态的复位读数

各列是对应数值不完全相等的试次数。72 维包含机械臂状态、各物体的位姿和速度以及零件编号。起点几何另量了 13 项，包括手与抓取点的相对位置。全部一致要求五类读数同时相等。没有复制或清空未观测的内部量。

| 比较 | 72 维状态不同 | 关节目标不同 | 加速度缓存不同 | 动作缓存不同 | 起点几何不同 | 全部一致 |
|---|---:|---:|---:|---:|---:|---:|""")
    for k,t in COMPS:
        r=p[k]['all']
        print('| '+t+' | '+' | '.join(f'{r[z]:,}' for z in ['relative','target','warm','seed_action','start','equal'])+' |')
    print("""
## 首步力与位置有没有变

位置是装配点相对于目标的三维坐标。表内按两个向量之差的长度统计。力差取两次装配接触力读数之差的绝对值。过线按严格大于 50 牛。换前序从原指令换成零臂指令，再复位从一次增加到两次。第一行是相同操作原样重复的参照。

| 比较 | 位置差 >0.01 毫米 | 位置差 >1 毫米 | 力差 >5 牛 | 新增超力 | 避开超力 | 净增超力 |
|---|---:|---:|---:|---:|---:|---:|""")
    for k,t in COMPS:
        r=p[k]['all']
        assert r['flip_rise']+r['flip_fall']==r['flip']
        left,right=k
        assert v[left]['counts'][2]==r['one'] and v[right]['counts'][2]==r['two']
        print('| '+t+' | '+' | '.join(f'{r[z]:,}' for z in ['position','large','loading','flip_rise','flip_fall'])+f" | {r['two']-r['one']:+,} |")
    print("""
## 排除准备步已结束的配对

下面的前两列只看两次准备都没有结束。后两列在此基础上要求前述五类复位读数也一致。列出分母以免把筛完的小组当全库。若分母为零，该对照无从判断。

| 比较 | 准备均未结束 | 超力翻转 | 其中读数也一致 | 其中超力翻转 |
|---|---:|---:|---:|---:|""")
    for k,t in COMPS:
        r=p[k]
        print('| '+t+' | '+' | '.join(f'{r[z][q]:,}' for z in ['live','equal_live'] for q in ['n','flip'])+' |')
    print("""
出现不同结果说明这套重复运行流程对细节敏感，不能仅凭一条输入就定位求解器内部的原因。只换准备步时，其余并行场景的接触与重置顺序也可能一起变化。相同读数的对照不能证明整个仿真器状态相同。所有试验单独运行，未改训练、正式评测或原始结果。

可复算材料为 reset_probe.py、test_reset_probe.py、reset_review.py、test_reset_review.py、reset120formal.json 和 reset_note.py。""")


if __name__=='__main__':
    make(Path(sys.argv[1]))
