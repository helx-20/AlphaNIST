"""Rebuild a concise transfer report from the audited paired summary."""
from pathlib import Path
import sys,json
import numpy as np
from transfer_panel import verify,LOCK,digest,BASE
from transfer_stats import SEED,NAMES,ORDER,differences
from steer_note import TASK


def interval(x):
    return '不可判' if x['joint'] is None else '[{:+.4f}, {:+.4f}]'.format(*x['joint'])


def render(root):
    r=json.loads((root/'transferFive91.json').read_bytes())
    d=r['stats']
    v=verify(r)
    assert digest(root/'TRANSFER_CN.md')==LOCK
    for age in ('early','late'):
        a=r[age]
        assert all(digest(root/k)==s for k,s in {**a['files'],**a['operator']}.items())
    assert d['seed']==SEED and d['draws']==5000 and tuple(d['items'])==NAMES
    assert d['family']==3 and d['primary']==NAMES[0]
    assert tuple(d['order'])==ORDER
    stats=d['items']
    for field in ('by_task','safety','timeout'):
        x=differences(np.array([t[field] for t in v]).T)
        for k,b in x.items():
            a=stats[k]
            if field=='by_task':
                assert b.tolist()==a[field] and b.sum()==a['net']==sum(a['by_bank'])
                assert abs(a['net']/1024.-a['pp'])<1.e-10
            else:
                assert b.sum()==a[field]
    main=stats['transfer']
    assert d['passed']==(main['direction']=='positive')
    earlier,later=d['transitions']
    assert earlier['net']==106 and main['net']==later['net']==v[3]['success']-v[2]['success']
    original=json.loads((root/'steerFive90.json').read_bytes())
    assert original['stats']['items']['plus_base']['reference_to_variant']==earlier['base_to_adjusted']
    for x,y in zip(original['records'],r['early']['records'],strict=True):
        for k in ORDER[:2]:
            assert x['models'][k]==y['models'][k] and x['logs'][k]==y['logs'][k]
    status='达到预定的复现条件' if d['passed'] else '没有达到预定的复现条件'
    print('# 不重新拟合动作头，均值修正在 84,000 轮还有效吗？')
    print()
    print(f"**{status}。** 同一份 84,000 轮模型，原策略 {v[2]['macro']:.4%}，修正后 {v[3]['macro']:.4%}。每 102,400 局成功数变化 {main['net']:+d}，差 {main['pp']:+.4f} 个百分点，三项同时 95% 区间 {interval(main)}。")
    print()
    print(f"同槽配对中，原来失败的有 {later['gained']} 局转为成功，成功转为失败的有 {later['lost']} 局。安全失败净变化 {main['safety']:+d} 局，纯超时 {main['timeout']:+d} 局。")
    print()
    print('## 原策略和修正后策略')
    print()
    print('| 训练轮次 | 策略 | 成功率 | 成功 | 安全失败 | 纯超时 |')
    print('|---:|---|---:|---:|---:|---:|')
    for i,x in enumerate(v):
        name=('原策略','顺向两倍')[i%2]
        print(f"| {(72000 if i<2 else 84000):,} | {name} | {x['macro']:.4%} | {x['success']:,} | {sum(x['safety']):,} | {sum(x['timeout']):,} |")
    print()
    print('| 配对比较 | 成功数变化 | 差，百分点 | 同时 95% 区间 |')
    print('|---|---:|---:|---:|')
    for name,k in zip(('84 千轮修正减原策略','84 千轮修正增益减 72 千轮修正增益','修正后的 84 千轮减修正后的 72 千轮'),NAMES,strict=True):
        x=stats[k]
        print(f"| {name} | {x['net']:+d} | {x['pp']:+.4f} | {interval(x)} |")
    print()
    print('首项检验均值修正在较晚模型上能否复现，只有同时区间下界为正才算通过。后两项已用到知道成绩的早期模型，属于探索。不能用某个增益单独显著、另一个不显著来推断两者有差异。')
    print()
    print('## 逐任务变化')
    print()
    print('每项各 20,480 局。安全异常优先于成功，安全失败和纯超时按各自轮次的原策略作基准。')
    print()
    print('| 任务 | 72 千轮成功数变化 | 84 千轮原成功率 | 84 千轮修正后 | 成功数变化 | 安全失败变化 | 纯超时变化 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for j,k in enumerate(TASK):
        old,new=v[2:]
        b,c=[x['by_task'][j] for x in (old,new)]
        early=v[1]['by_task'][j]-v[0]['by_task'][j]
        u,t=[new[q][j]-old[q][j] for q in ('safety','timeout')]
        assert c-b==-u-t==main['by_task'][j]
        print(f"| {k} | {early:+d} | {b/20480:.3%} | {c/20480:.3%} | {c-b:+d} | {u:+d} | {t:+d} |")
    print()
    print('84 千轮五库按 8741、2454000、2454100、2454200、2454300 顺序，成功数变化依次为 '+'、'.join(f'{x:+d}' for x in main['by_bank'])+'。分项仅作描述。')
    print()
    print('## 复核范围')
    print()
    print('沿用[事先登记的设置](TRANSFER_CN.md)。两个检查点各用自己的价值函数和每维噪声，修正方向都用 72 千轮学到的动作头。只在前 350 步对均值加 2σv。新策略仍受原来的 0.9 限幅和 15 秒时限约束。两个轮次的模型均没有再训练。')
    print()
    for name,tag,j in [('early','vplus72',72),('late','vplus84',84)]:
        row=r[name]['charges'][tag]
        print(f"- {j} 千轮平均消耗平方预算 {row['mean']:.5f}，{row['saturated']:,} 局触及 0.25 上限，乘两倍后最大单步长度 {row['peak']**.5:.4f}。")
    print()
    print(f"逐批复核 20 份原件的模型、卡序、种子、初态、位姿、任务、道序和槽号，并与 [72 千轮结果](STEER_RESULT_CN.md) 逐库核对。五库五任务分 25 层，按 37,530 个库内初态槽同步重抽 5,000 次，种子 {SEED}，三项最大绝对标准化偏差的 95% 分位为 {d['critical']:.6f}。同一套测试库已多次使用。区间只覆盖给定模型的评测抽样误差，不代表新的训练种子或新任务。")
    print()
    print('[逐库对照](transferFive91.json) · [执行](transfer_policy.py) · [核验](transfer_panel.py) · [统计](transfer_stats.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
