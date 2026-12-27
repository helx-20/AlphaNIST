"""Regenerate the GAE diagnostic from upper triangles of the distinct-block signal products."""
import sys
from pathlib import Path
import numpy as np
from gae_run import groups,CODE,POLICY
from gae_stats import LAM,NAMES,FIELDS,METRICS,inference
from variance_note import SCALE,ci,match,read,stamps,pct


def verify(d,ref,pin,reps=10000):
    assert d['version']==ref['version']==CODE and d['policy']==ref['policy']==POLICY
    assert d['reference']==pin and d['mode']==ref['mode']=='formal'
    assert tuple(d['lam'])==LAM
    assert d['scheduled']==[[g.start,g.stop] for g in groups('formal')]
    assert len(d['blocks'])==len(ref['measure'])==288 and len(ref['records'])==576
    assert len(d['rows'])==192
    assert d['max_gap']==max(row['gap'] for x in d['blocks'] for row in x['cards'])<.001
    assert len({r['vector'] for r in d['blocks']})==288
    assert 0.<min(b['mass'] for r in d['blocks'] for b in r['cards'])
    for i,b in enumerate(d['blocks']):
        assert b['binding']==pin and b['index']==52100+i and b['code']==d['code']
        assert b['policy']==d['policy'] and b['lam']==d['lam']
        assert b['center']==(None if i<96 else d['center'])
        cards=b['cards']
        assert len(cards)==2
        for j,q in enumerate(cards):
            u=ref['records'][2*i+j]
            tape=u['rows']['reference']
            assert q['count']==tape['paths']==u['reference'] and q['steps']==tape['rows']
            assert q['rank']==u['rank']==j and q['tape']==tape['sha'] and 0<=q['gap']<.001
            assert u['index']==b['index']
        v=np.sum([[c['count'],c['steps'],*c['raw']] for c in cards],axis=0)
        np.testing.assert_allclose(v,ref['measure'][i][:4],rtol=1.e-11,atol=1.e-8)
        w=np.sum([c['variance'] for c in cards],axis=0)
        if i>=96:
            match(d['rows'][i-96],np.r_[v[:2],w.ravel()].tolist())
        else:
            assert not w.any()
    stats=inference(np.asarray(d['rows']),np.asarray(d['pairs']),reps)
    match(d['stats'],stats)
    return stats


def conclusion(stats,m,n):
    d=stats['interpretation'][m][n]
    s=stats['scales'][m]
    begin=f"λ 为 {dict(half='0.5',zero='0')[n]} 时，直接方差变化为 {pct(s[n+'_change']['value'])}。"
    if not d['eligible']:
        return begin+'原信号或方向内积尚不能确认正，不解释放大后的比例。'
    if d['matched_halved']:
        answer='同投影方差降幅通过过半判据。'
    elif s[n+'_D']['lower']>0:
        answer='同投影方差降幅排除了过半。'
    else:
        answer='同投影方差降幅是否过半尚未分清。'
    return begin+f"调回原方向强度后变化为 {pct(d['matched']-1)}。"+answer


TITLES=dict(change='直接方差变化（%）',b='与原均值的内积 b',c='新均值平方 c',
            shift='均值偏移平方 p',along='原方向变化 b−a',D='同投影过半检验 D',
            Q='正交偏移检验 Q',mse='原倍率均方误差变化（%）')


def render(x,links):
    r=x['stats']
    lines=['# 更早的动作少看几步未来，波动和信号怎样变化？','',
           ' '.join(conclusion(r,'raw',k) for k in NAMES),'',
           '**改变 GAE 的 λ 可能改变平均梯度。** 只要价值预测有误差，缩短结果向前传递的范围就可能改变方向。此处把这种变化与[保留期望的逐步校正](HERMITE_RESULT_CN.md)分开解释，不据此判断成功率。','',
           f"在 72,000 轮冻结策略的 {r['reference']:,} 个完整留出开局、{r['steps']:,} 步上重放。三组保留相同动作、时长、奖励、折扣 γ = 0.995、32 步段末预测和开局权重，原值 λ = 0.9。短测只验证代码。",'',
           '## 直接比较与调回原投影强度的比较','',
           '以下均为点估计。原方向强度 100% 表示在原均值方向上的投影相同。只有原信号与方向内积的同时区间下端均为正时才列调整量。正交偏移和均方误差均为调整后的数，前者除以原信号平方，后者除以原估计的方差。','',
           '| 尺度 | λ | 直接方差变化 | 原方向强度 | 同投影方差变化 | 正交偏移平方 | 同投影均方误差变化 |','|---|---:|---:|---:|---:|---:|---:|']
    for m in METRICS:
        for n,l in zip(NAMES,LAM[1:],strict=True):
            d=r['interpretation'][m][n]
            raw=r['scales'][m][n+'_change']
            text=f"| {SCALE[m]} | {l:g} | {pct(raw['value'])} | "
            if d['eligible']:
                text+=f"{d['strength']:.3%} | {pct(d['matched']-1.)} | {d['orthogonal']:.3%} | {pct(d['mse_ratio']-1.)} |"
            else:
                text+='— | — | — | — |'
            lines.append(text)
    lines+=['','异批内积估计会波动，正交偏移平方的估计可能小于零，保留原值。均方误差以 262,144 步为一个预算换算。','',
            '## 两种尺度共 34 项同时 95% 区间','',
            '方向与偏移均按原梯度在一个预算下的方差折算。a 是原均值平方。D = R a² − b²/2，R 为直接方差比。在 a、b 确认正的条件下，D 上端低于零才判同投影方差降幅超过一半。Q = ac − b²。同投影下的均方误差比为 1/2 + (D + aQ)/b²。','']
    for m in METRICS:
        t=r['scales'][m]
        lines+=['### '+SCALE[m],'','原均值平方 a 为 '+ci(t['a'],1,6)+'。','',
                '| 项目 | λ = 0.5 | λ = 0 |','|---|---:|---:|']
        for k in FIELDS:
            scale,digits=(100.,3) if k in ('change','mse') else (1.,7)
            lines.append('| '+TITLES[k]+' | '+' | '.join(ci(t[n+'_'+k],scale,digits) for n in NAMES)+' |')
        cert=[str(l) for n,l in zip(NAMES,LAM[1:],strict=True) if r['interpretation'][m][n].get('mse_halved')]
        lines+=['',('λ 为 '+'、'.join(cert)+' 时，' if cert else '两组均未能')+'用 D 的上端加 a、Q 区间端点乘积的最大值确认同投影均方误差降幅超过一半。','']
    lines+=['## 复算','',
            f"前 96 批分成两份各 48 批，为每组独立估计两份中心。后 192 批按两段各 96 批配对重抽 {r['reps']:,} 次，同一原批重复抽中时仍排除自乘。临界倍数 {r['critical']:.5f}。区间给定两份中心，对很弱的信号和接近退化的二次项只作近似。重放原优势的最大相对误差为 {x['max_gap']:.3g}。",'',
            '汇总文件按双卡批保存三组带权梯度总和的异批内积。pairs 中先分原始与固定分母两列，再按批号从小到大取严格上三角，每对按原与原、原与 0.5、0.5 与 0.5、原与 0、0 与 0 的次序保存双向和。','',
            '见[预先登记](HERMITE_TRACE_CN.md)、[统计方法](gae_stats.py)、[还原与核验](gae_note.py)。在 official 目录运行 python gae_note.py . 可重生成本页。','',
            '、'.join(stamps(*p) for p in links)+'。']
    return '\n'.join(lines)


def report(root):
    names=['gae95formal.json','gae95pilot.json','fv94formal.json']
    entries=[read(root/n) for n in names]
    (dig,d),(trial,p),(pin,ref)=entries
    assert p['reference']==ref['trial'] and p['mode']=='pilot'
    assert p['stats'] is None and p['pairs'] is None and p['max_gap']<.001
    assert p['code']==d['code'] and len(p['blocks'])==4
    verify(d,ref,pin)
    return render(d,[(n,item[0]) for n,item in zip(names,entries,strict=True)])


if __name__=='__main__':
    print(report(Path(sys.argv[1])))
