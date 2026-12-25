"""Separate age windows, quotas and lifetime costs on one realized training trace."""
from pathlib import Path
import json,sys
import numpy as np
from mixed_clocks import PLANS,ARCS,WORDS,FIELDS,SHIFT,TASKS,BAND

LABEL=dict(zip(PLANS,('原全局','四窗全局','均分','倾斜'),strict=True))
BANDS=['窗外',*[f'{a}–{b}' for a,b in ARCS]]
AGES=['32–39','40–63','64–71','72–95','96–103','104–120','121–128']


def roll(d):
    assert tuple(d['plans'])==PLANS and d['fields']==FIELDS and d['groups']==SHIFT
    assert d['words']==WORDS and d['windows']==[list(x) for x in ARCS] and d['tasks']==TASKS
    assert d['updates'] in (36,4000)
    assert d['columns']==['available','eligible_128','selected','selected_128','requested']
    rows=d['ranks']
    assert len(rows)==2
    z={k:sum(r[k] for r in rows) for k in ['usable','exposed','complete','safety','timeout']}
    assert 0<z['complete']<=z['exposed']<=z['usable']
    capacity=np.sum([r['capacity'] for r in rows],0)
    assert capacity.shape==(21,) and capacity.sum()==2*(d['updates']*4-1)
    z['capacity']=int(np.arange(21)@capacity)
    arms=z['arms']={}
    for p in PLANS:
        a=arms[p]={k:np.sum([r['arms'][p][k] for r in rows],0) for k in rows[0]['arms'][p]}
        t=a['complete']
        assert t[0]==sum(a['ages']) and 0<t[0]<=z['complete']
        assert t[0]<=t[1]<=t[0]*350 and t[2]+t[3]<=t[0] and t[4]+t[5]<=t[2]+t[3]
        for part in ('by_window','by_phase','by_task'):
            np.testing.assert_allclose(t,np.sum(a[part],0),rtol=1.e-9,atol=1.e-9)
        x=a['access']
        assert (x[0]>=x[1]).all() and (x[2]>=x[3]).all() and (x[:2]>=x[2:4]).all()
        assert x[2].sum()<=z['capacity']
        if p in WORDS:
            assert np.all(x[4]>=x[2]) and x[4].sum()==z['capacity']
        assert (x[1,1:]<=z['exposed']).all()
        assert x[3].sum()>=t[0]
        np.testing.assert_array_equal(a['by_window'][:,0],np.bincount(BAND[:129],a['ages']))
        for j,span in enumerate(ARCS,1):
            start,stop=span
            assert a['by_window'][j,0]==sum(a['ages'][start:stop+1])
        assert not a['ages'][:32].any()
    changes=z['changes']={}
    for i,left in enumerate(PLANS):
        for right in PLANS[:i]:
            k=left+'_'+right
            b=changes[k]=np.sum([r['changes'][k] for r in rows],0)
            assert sum(b[:4])==arms[left]['complete'][0] and b[4]+sum(b[:3])==arms[right]['complete'][0]
    return z


def rate(x,y):
    return f'{100*x/y:.3f}%' if y else '—'


def label(k):
    return ' 对 '.join(LABEL[a] for a in k.split('_'))


def render(d):
    z=roll(d)
    arms=z['arms']
    assert d['updates']==4000
    h,w,a,b=[arms[p]['complete'] for p in PLANS]
    l=['# 真实开局中不同年龄如何竞争分裂名额','']
    line=l.append
    r=arms['head']['ages']
    line(f'**原全局排序已经将 {sum(r[32:64])/h[0]*100:.1f}% 的名额给了 32–63 步。** 其中 32–39 步占 {sum(r[32:40])/h[0]*100:.1f}%。若只保留四个窗口，再让所有候选一起竞争，第一档占 {arms["windows"]["by_window"][1,0]/w[0]*100:.1f}%。倾斜分配将第一档设为一半。与原全局相比，32–39 步占比略升，32–63 步合计占比下降。与四窗全局相比，第一档占比下降。')
    line('')
    line(f'倾斜名单的原道后续步数比均分少 {(1-b[1]/a[1])*100:.1f}%，但比原全局多 {(b[1]/h[1]-1)*100:.1f}%。相对原全局多命中 {int(b[2]-h[2]):,} 局安全失败、{int(b[3]-h[3]):,} 局纯超时。原道后续步数衡量占用量级，不能据此推算副本实际轨迹或策略梯度方差。')
    line('')
    line('## 同一条训练记录的四次回放')
    line('')
    line(f'用第 72,000–76,000 轮[学习比值组](RENEW_OUTCOME_CN.md)两卡实测的开局、初始权重和每八步的评分。排除被副本取代的抽样后，共有 {z["usable"]:,} 次实际开局。每次最多 20 个副本，且不超过刚重置道数的一半，累计可供 {z["capacity"]:,} 份。每个方案各记一份入选历史，仅该方案选中过的开局不再竞争。先逐次对齐原方案的开局编号、选择顺序和时刻。')
    line('')
    line('原全局按预计节省量与预计占用步数之比排序，年龄范围 32–128 步。四窗全局只保留 32–39、64–71、96–103、121–128 步，排序不变。均分和倾斜仅在窗内排序，分配比例依次为 1∶1∶1∶1 和 4∶2∶1∶1。窗口各宽八步，活到该窗口的开局在其中至多竞争一次。')
    line('')
    line('将各档标为 1 至 4。均分循环取 12341234，倾斜循环取 12131214。取当时实际可用名额数，每过一个 32 步采样段，起始位置轮转一格，两卡错开四格。某档不足则留空。末档的实际年龄取 121–128 步，以便沿用已有评分器的年龄范围。')
    line('')
    line('| 方案 | 全程入选 | 空余 | 32–39 | 64–71 | 96–103 | 121–128 | 其余 |')
    line('|---|---:|---:|---:|---:|---:|---:|---:|')
    for p,u in arms.items():
        v=u['access'][2]
        line(f'| {LABEL[p]} | {v.sum():,} | {z["capacity"]-v.sum():,} | '+' | '.join(f'{i:,}' for i in [*v[1:],v[0]])+' |')
    line('')
    line('## 两种入选率')
    line('')
    line(f'共同分母为末次检查前能完整观察到 128 步的 {z["exposed"]:,} 个开局，包含提前结束者。条件分母仅保留到该窗检查时仍存活、且本方案此前未选过的开局。此前在原训练分过、但在另一方案未选中的原道，仍可按原轨迹参与后者。')
    line('')
    line('| 方案 | 年龄 | 可选开局 | 入选 | 占共同分母 | 占可选开局 |')
    line('|---|---|---:|---:|---:|---:|')
    for p,u in arms.items():
        for j in range(1,5):
            available=u['access'][1,j]
            n=u['access'][3,j]
            line(f'| {LABEL[p]} | {BANDS[j]} | {available:,} | {n:,} | {rate(n,z["exposed"])} | {rate(n,available)} |')
    line('')
    line('## 选中之后原道实际走了多长')
    line('')
    line(f'以下保留出生后有完整 350 步观察期的 {z["complete"]:,} 个开局，包括安全失败 {z["safety"]:,} 局、纯超时 {z["timeout"]:,} 局。仅在统计时剔除末段出生者，排位时仍保留同刻所有竞争者。每个开局只看原道至首次终止，不统计副本道或其后重置。')
    line('')
    line('| 方案 | 入选 | 剩余步数 | 每份步数 | 安全失败 | 纯超时 | 每万步安全失败 | 每万步纯超时 | 失败前至少 6 步 |')
    line('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for p,u in arms.items():
        n,c,s,t,b6=u['complete'][:5]
        line(f'| {LABEL[p]} | {n:,.0f} | {c:,.0f} | {c/n:.2f} | {s:,.0f} | {t:,.0f} | {s/c*1e4:.3f} | {t/c*1e4:.3f} | {b6:,.0f} |')
    line('')
    line('最后一列包括两类失败。按每万原道剩余步数统计，倾斜名单没有多命中安全失败。特别是增加末段名额会选入更多最终超时的长局。')
    line('')
    line('| 方案 | '+' | '.join(AGES)+' |')
    line('|---|'+'---:|'*len(AGES))
    for p,u in arms.items():
        age=u['ages']
        bins=[sum(age[i:j+1]) for i,j in [map(int,k.split('–')) for k in AGES]]
        assert sum(bins)==u['complete'][0]
        line(f'| {LABEL[p]} | '+' | '.join(f'{i:,}' for i in bins)+' |')
    line('')
    line('末档的每个实际年龄单列如下。若同一原道在两种方案分别于第三、四档入选，从上一个窗口到该窗口可能间隔 24 或 32 步。')
    line('')
    line('| 方案 | '+' | '.join(str(i) for i in range(121,129))+' |')
    line('|---|'+'---:|'*8)
    for p,u in arms.items():
        line(f'| {LABEL[p]} | '+' | '.join(f'{i:,}' for i in u["ages"][121:])+' |')
    line('')
    line('## 同一原道改了时点，还是换了原道')
    line('')
    line('| 比较 | 同刻选中 | 前者更早 | 前者更晚 | 仅前者 | 仅后者 |')
    line('|---|---:|---:|---:|---:|---:|')
    for k,v in z['changes'].items():
        line(f'| {label(k)} | '+' | '.join(f'{i:,}' for i in v)+' |')
    line('')
    line('## 如何使用这份结果')
    line('')
    line('开局、评分、原道结局、空道数和策略都来自原全局排序的训练。新名单未改变这些记录。实际改动后，原道所处环境、可用名额和之后的策略也可能变化。命中次数只回答在这批原道上选中了什么，不能据此判断每对分支的梯度差或训练提速。')
    line('')
    line('同龄冻结试验可以检验均分和倾斜之间的差别。若要替换真实训练的全局排序，还要在不同年龄共同竞争时直接比较两者。')
    line('')
    line('[逐卡统计](mixedClocks4000.json) · [名单重放](mixed_clocks.py) · [轮转和边界测试](test_mixed_clocks.py) · [同龄试验方案](SEQUENCE_CN.md)')
    return '\n'.join(l)


if __name__=='__main__':
    print(render(json.loads((Path(sys.argv[1])/'mixedClocks4000.json').read_bytes())))
