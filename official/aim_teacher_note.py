"""Compare deployment without the frozen policy against evaluating that policy with feedback."""
import json,sys
from pathlib import Path
import numpy as np
from aim_teacher import AGES,TAGS,METHODS,NAMES,SEED,DIRECT,GOAL,label,digest,means

FILE='aimTeacher80.json'
DESC=('不分裂','只分裂','全维回起点','全维跟目标','沿建议方向回起点','沿建议方向跟目标')


def readback(folder):
    d=json.loads((folder/FILE).read_bytes())
    assert d['reference']==GOAL and d['files']['targetFive93.json']==DIRECT
    assert d['draws']==5000 and d['seed']==SEED and d['trials']==102400
    assert d['ages']==list(AGES) and d['methods']==list(METHODS) and d['tags']==list(TAGS)
    assert d['outcomes']==['clean','safety','timeout'] and d['family']==len(d['items'])==12
    assert set(d['files'])=={'aimFull80.json','targetFive93.json','AIM_TRAIN_CN.md',*(f'aimPoint{a}.json' for a in AGES)}
    assert all(digest(folder/k)==v for k,v in d['files'].items())
    base=json.loads((folder/'targetFive93.json').read_bytes())['totals'][GOAL]
    data=json.loads((folder/'aimFull80.json').read_bytes())['totals']
    counts=np.asarray(d['counts'])
    assert counts.shape==(6,8,5,3,3) and counts.dtype.kind in 'iu'
    assert counts.min()>=0 and (counts.sum((3,4))==20480).all()
    for i,f in enumerate(('by_task','safety','timeout')):
        assert (counts.sum(-1)[...,i]==base[f]).all()
        assert counts.sum(-2)[...,i].tolist()==[[data[label(m,a)][f] for a in AGES] for m in METHODS]
    gained=counts[...,1:,0].sum(-1)
    lost=counts[...,0,1:].sum(-1)
    net=(gained-lost).sum(2)
    vals=means(net.ravel()/1024.)
    assert set(d['items'])==set(NAMES) and d['critical']>0.
    for k,v in d['items'].items():
        np.testing.assert_allclose(vals[k],v['pp'],rtol=0,atol=2.e-12)
        assert v['se']>0.
        lo,hi=v['joint']
        np.testing.assert_allclose([lo,hi],v['pp']+d['critical']*np.array([-v['se'],v['se']]))
        assert v['direction']==('positive' if lo>0 else 'negative' if hi<0 else 'unresolved')
    return d,counts,gained,lost,net,base['success']


def report(folder):
    d,c,g,l,n,base=readback(folder)
    items=d['items']
    def ci(k):
        v=items[k]
        a,b=v['joint']
        return f"{v['pp']:+.4f} [{a:+.4f}, {b:+.4f}]"
    print('# 续训后单独运行策略，能否超过起点直接应用动作建议？\n')
    names=[t for t in TAGS if items[t+'_eight']['direction']=='positive']
    below=[t for t in TAGS if items[t+'_eight']['direction']=='negative']
    if names:
        print('**八点均值明确高于直接执行目标的组为 '+'、'.join(names)+'。**')
    else:
        print('**六组中还没有一组的八点均值能确认超过直接执行目标。**')
    if below:
        print('八点均值明确低于直接执行目标的组为 '+'、'.join(below)+'。')
    print(f'\n参照为 [72,000 轮直接执行目标](AIM_TARGET_RESULT_CN.md)，成功 {base:,} / 102,400 局，成功率 {base/1024:.4f}%。它每步用冻结的动作头修正均值。训练组评测时只运行策略本身，保留各自策略的噪声。下表包括不分裂与只分裂两组，用来判断正常续训能追上多少。\n')
    print('## 五库平均成功率差\n')
    print('差值为各组减直接执行目标，单位为百分点，括号中为 12 项同时 95% 区间。后四点是 77,000–80,000 轮。\n')
    print('| 组别 | 八点平均成功率 | 八点平均差 | 后四点平均差 |')
    print('|---|---:|---:|---:|')
    for i,t in enumerate(TAGS):
        print(f'| {t} {DESC[i]} | {(base+n[i].mean())/1024:.4f}% | {ci(t+"_eight")} | {ci(t+"_last")} |')
    print('\n## 同一个测试初态上，哪些结局变了？\n')
    print('每一列为各轮平均局数。转好指直接执行失败而该组成功，转差反之。安全失败和超时按各自总数相减，负数表示减少。以安全失败为先，一局只计一种结局。\n')
    print('| 组别 | 转好 | 转差 | 净增成功 | 安全失败变化 | 纯超时变化 |')
    print('|---|---:|---:|---:|---:|---:|')
    delta=(c.sum(-2)-c.sum(-1)).sum(2).mean(1)
    np.testing.assert_array_equal(delta.sum(1),np.zeros(6))
    np.testing.assert_array_equal(delta[:,0],n.mean(1))
    for i,t in enumerate(TAGS):
        print(f'| {t} | {g[i].sum()/8:.3f} | {l[i].sum()/8:.3f} | {delta[i,0]:+.3f} | {delta[i,1]:+.3f} | {delta[i,2]:+.3f} |')
    print('\n## 各轮净增成功局数\n')
    print('| 千轮 | '+' | '.join(TAGS)+' |')
    print('|---:|'+'---:|'*6)
    for a,row in zip(AGES,n.T,strict=True):
        print(f'| {a} | '+' | '.join(f'{v:+,}' for v in row)+' |')
    print('\n## 解释范围\n')
    print('在看到直接目标以及 J、L 首点后增加的探索性比较。用了既有的测试结果，没有补抽新的轨迹。八点主比较仍以[原方案](AIM_TRAIN_CN.md)为准。此处相对直接目标的变化包含参数、状态分布与学得的动作标准差等共同变化，不能单独归给分裂或训练时的动作建议。')
    print(f'\n[逐局复算](aim_teacher.py)在五库五任务各层内按初态槽配对重抽 {d["draws"]:,} 次，共 37,530 个槽。先用每轮结局减同一个直接目标结局，再将槽内所有道、各组各轮一起带入重抽。各层按实际抽中的局数还原比率后等权，种子 {SEED}，最大绝对标准化差的临界倍数 {d["critical"]:.5f}。仅涉及给定训练曲线的测试初态不确定性。详见[逐任务互转表及区间]({FILE})。')


if __name__=='__main__':
    report(Path(sys.argv[1]))
