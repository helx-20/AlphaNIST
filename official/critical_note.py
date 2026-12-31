"""Use rates over the observed prefixes, separating deterministic changes and unresolved outcomes."""
from pathlib import Path
import json,sys,hashlib

TASKS=['大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45']


def rate(a,b=1):
    return f'{100*a/b:.2f}%' if b else '无分母'


def span(v):
    a,b=map(rate,v)
    return a if a==b else a+' 至 '+b


def fmt(x):
    return str(int(x)) if float(x).is_integer() else f'{x:.2f}'


def note(root):
    def read(name):
        return json.loads((root/(name+'124.json')).read_bytes())
    clock=read('criticalClock')
    c=read('criticalCover')
    d=read('criticalRepeat')
    p=c['proof']
    assert p==d['proof'] and p['first']==40 and p['phase']==clock['archive']
    assert p['clock']==clock['rule'] and p['trials']==102400
    old=c['groups']['98']
    new=c['groups']['100']
    assert d['risk']==old['risk']
    r=old['results']
    t=clock['results']['-1']
    assert t['h32']['sure']==398 and t['h1']['added']==1996
    assert old['mass']==new['mass']==10240 or all(abs(y['mass']-10240)<1e-5 for y in (old,new))
    print('# 检查力的时点改变，原来判为高风险的初态还找得准吗')
    print()
    print('固定训练在最后两千轮抽样时用的关键度模型，每库、每项任务取分数最高的一成，共 10,240 局。用同一批十万轮策略的六成噪声轨迹，看这份名单能覆盖多少种不同的风险。')
    a=r['h32']
    z=r['h1']
    print()
    print(f"按原来的动作末判据，这一成覆盖了 **{rate(*a['force'][::-1])} 的超力** 和 **{rate(*a['sure'][::-1])} 的全部失败**。原本成功但中间超过 50 牛的 1,996 局中，有 {fmt(z['added'][1])} 局在这份名单里，占 {rate(*z['added'][::-1])}。只比较这份既定名单，换标签后能否学出更好的名单要单独检验。")
    print()
    print('## 保留末次判定，逐级加密读数')
    print()
    print('每个动作持续 40 毫秒。下表各行都包含末次读数，原超力仍算失败。出现更早一次越线就停止，原来会通过的轨迹能否通过，可据现有记录算出。其他原因失败的场景也可能提前超力，总失败数只计一次。')
    print()
    print('| 读数间隔 | 越线局 | 新增越线的原成功局 | 回算成功率 | 前一成覆盖超力 | 覆盖新增 | 覆盖总失败 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for b in (32,16,8,4,2,1):
        q=r[f'h{b}']
        v=t[f'h{b}']
        assert q['force'][0]==v['force'] and q['sure'][0]==v['sure'] and not v['unknown']
        print(f"| {1.25*b:g} 毫秒 | {v['force']:,} | {v['added']:,} | {rate(v['win'],102400)} | {span(q['contact'])} | {rate(*q['added'][::-1]) if b<32 else '—'} | {span(q['failure'])} |")
    print()
    print('## 只挪动检查时点，每个动作仍只看一次')
    print()
    print('把判定时点从 40 毫秒移到 20 毫秒，已录轨迹里的超力局从 314 到 357。两组中只有 28 局重叠。原成功中 329 局变失败。原超力中 13 局原本同时装配成功，移时后没有越线，可以恢复成功。余下 273 局在原超力处中断，之后能否成功未知。')
    print()
    print('因此 20 毫秒的成功数在 101,686 到 101,959 之间。总数只差 43 局不能当作成功率损失。这些范围都假设检查时点改变前后共用已有轨迹，装配成功和其他终止仍在动作末判断。')
    print()
    print('| 动作内时点 | 已见越线 | 与末次重合 | 新失 | 已救回 | 未决 | 成功率范围 | 前一成覆盖全部失败的范围 |')
    print('|---|---:|---:|---:|---:|---:|---|---|')
    for step in (8,16,24,32):
        v=t[f't{step}']
        q=r[f't{step}']
        print(f"| {1.25*step:g} 毫秒 | {v['force']} | {v['retained']} | {v['added']} | {v['saved']} | {v['unknown']} | {span([v['win']/102400,v['upper']/102400])} | {span(q['failure'])} |")
    print()
    print('成功率下界把未决全当失败，上界全当成功。覆盖率下界把未决中名单外的算失败，上界对调。边界并列按进入名单的份额从低到高和从高到低各排一次，枚举未决中会失败的局数取界。实际换规则重跑可能改变仿真时序。')
    print()
    print('## 同一初态再试一次')
    print()
    print('从已成功的试次出发，只看同库同一初态至少另测了一次的情形。每个成功试次，把其他试次的超力率和总失败率当作这一次对应的复试比例。对照是没有达到本行连续读数门槛的成功试次，按库、任务、同一关键度十分位调成与有峰组相同的构成。')
    print()
    print('| 连续读数门槛 | 有峰且可复试 | 有对照 | 另一次超力 | 对照超力 | 另一次总失败 | 对照总失败 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for cut in (1,2,4,8):
        y=d['results'][str(cut)]['-1']
        n=y['matched']['count']
        x1,x2=y['matched']['contact_or_any']
        a1,a2=y['reference']
        print(f"| ≥{cut} 次 | {y['peak']['count']:,} | {n:,} | {rate(x1,n)} | {rate(a1,n)} | {rate(x2,n)} | {rate(a2,n)} |")
    print()
    print('这张表是探索性对照。每次复试都按原末值判断，排除起点试次本身。试次可能互为对照，起点在组内仍有差异，不能当作独立训练或因果结论。')
    print()
    print('## 哪些任务、哪个版本')
    print()
    print('| 名单 | 原超力数 | 覆盖原超力 | 原总失败数 | 覆盖原总失败 | 成功局中的峰值数 | 覆盖这些峰值 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for name,b in list(zip(TASKS,old['tasks']))+[('98 千轮汇总',old['results']),('100 千轮汇总',new['results'])]:
        f=b['h32']['force']
        q=b['h32']['sure']
        h=b['h1']['added']
        print(f"| {name} | {f[0]} | {rate(*f[::-1])} | {q[0]} | {rate(*q[::-1])} | {h[0]} | {rate(*h[::-1])} |")
    print()
    print('用安全失败与超时两个概率之和给初态打分。每个初态在不同道上有多次记录，先平均同槽动作前的分数，再按实际试次份额取前一成。真实训练还包含基础抽样、历史加份和重开。表中固定名单只隔离关键度的排序作用。')
    print()
    print('五库 37,530 个不同初态，共 102,400 局。全部 40 批的起点观测摘要、初态编号、摩擦、首动作均值和执行值已同原力记录核对。只用起点观测做预测。没有更新策略、重新标注正式成绩或用五库拟合新标签。')


if __name__=='__main__':
    note(Path(sys.argv[1]))
