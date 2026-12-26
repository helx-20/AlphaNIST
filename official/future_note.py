"""Validate the training lock and rederive every joint control contrast from the paired blocks."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from future_stats import TESTS,MAIN,BOTH,AXES,NAMES,COUNT,REPS,SEED,describe
from control_fit import WIDTH,PENALTY,CUTOFF
from future_report import CODE,NEW,MODEL,CENTER

INDEX={'pilot':(26910,4),'fit':(26100,96),'formal':(26100,192)}


def compare(a,b):
    if isinstance(b,dict):
        assert isinstance(a,dict) and set(a)==set(b)
        for k,v in b.items():
            compare(a[k],v)
    elif isinstance(b,(list,float)):
        np.testing.assert_allclose(a,b,rtol=3.e-10,atol=2.e-13,equal_nan=False)
    else:
        assert type(a)==type(b) and a==b


def check_fit(z,records):
    assert z['steps']==sum(a['rows'] for a in records)
    assert z['rows']==len(z['beta'])==WIDTH and 0<z['used']<=WIDTH
    assert z['ridge']==PENALTY and z['cutoff']==CUTOFF
    assert np.isfinite(z['beta']).all()
    assert np.isfinite([z[k] for k in ('constant','weighted','loss','one_step')]).all()
    np.testing.assert_allclose(z['constant_loss'],-z['constant']**2,rtol=1.e-12,atol=1.e-14)
    assert z['loss']<=z['constant_loss']+1.e-9*max(1.,abs(z['loss']))


def validate(folder):
    data={}
    prior={}
    for stage,(i,n) in INDEX.items():
        b=(folder/f'future76{stage}.json').read_bytes()
        x=json.loads(b)
        assert x['prior']==prior and x['mode']==stage and x['count']==n
        assert (x['version'],x['actual'],x['refit'],x['center']['sha'])==(CODE,NEW,MODEL,CENTER)
        assert x['window']==[352,416] and x['ref']==256 and x['cap']==32 and x['end']==768
        records=x['records']
        assert [(r['index'],r['rank']) for r in records]==[(k,j) for k in range(i,i+n) for j in (0,1)]
        assert len({r['file'] for r in records})==len({r['rng'] for r in records})==2*n
        assert all(0<=a['copies']<=min(a['all_pairs'],256) for a in records)
        assert 0<=x['max_contraction']<.001
        assert x['max_contraction']==max(a['gap'] for a in records[:192])
        b0=x['fit']['state']
        h=x['fit']['noise']
        check_fit(b0,records[:192])
        assert h['ridge']==PENALTY and h['cutoff']==CUTOFF and 0<h['used']<=h['rows']==WIDTH
        assert np.isfinite(h['mass']) and h['mass']>0.
        assert np.shape(h['coef'])==(WIDTH,8) and np.isfinite(h['coef']).all()
        assert all(np.shape(h[k])==(8,) and np.isfinite(h[k]).all() for k in ('loss','constant'))
        assert (np.asarray(h['loss'])<=-np.square(h['constant'])+1.e-10).all()
        t=[r['trace_checks'] for r in records[:192]]
        if stage=='pilot':
            assert np.shape(t)==(8,1,2) and 0<=np.min(t)<=np.max(t)<.001
        else:
            assert all(row==[] for row in t)
        data[stage]=x
        prior[stage]=sha256(b).hexdigest()
    a,f,d=[data[k] for k in INDEX]
    assert a['max_gap']<.001 and a['proofs'] and not f['proofs'] and not d['proofs']
    assert not set(t['rng'] for t in a['records'])&set(t['rng'] for t in d['records'])
    assert f['records']==d['records'][:192] and d['fit']==f['fit'] and 'held' not in f
    assert a['held']['stats'] is None
    rec=d['records'][192:]
    y=d['held']
    u=np.asarray(y['measure'])
    assert u.shape==(96,COUNT) and np.isfinite(u).all()
    expected=np.asarray([[v['reference'],v['births'],v['steps']] for v in rec]).reshape(96,2,3).sum(1)
    np.testing.assert_array_equal(u[:,[0,7,26]],expected)
    assert y['reference']==sum(r['reference'] for r in rec)
    assert y['openings']==sum(r['births'] for r in rec)
    assert sum(r['copies'] for r in rec)<=u[:,26].sum()<=350*sum(r['copies'] for r in rec)
    s=y['stats']
    assert s['family']==32 and s['draws']==REPS and s['seed']==SEED
    assert list(s['values'])==list(TESTS) and 0<s['defined']<=32
    compare(y,describe(u,True))
    return a,f,d,prior


def cell(v):
    p=v['value']*100
    if v['joint'] is None:
        return f"{p:+.4f}%（退化）"
    l,h=np.multiply(100.,v['joint'])
    return f"{p:+.4f}% [{l:+.4f}, {h:+.4f}]"


def direction(v):
    ci=v['joint']
    if ci is None:
        return '区间退化'
    return '降低' if ci[1]<0. else '升高' if ci[0]>0. else '未分出'


def render(p,f,q,sig):
    d=q['held']
    s=d['stats']
    rows=q['records'][192:]
    sel=sum(v['copies'] for v in rows)
    cost=d['costs']
    v=s['values']
    print('# 用后续动作的随机扰动校正先前动作')
    print()
    print('**'+('后续噪声校正与分裂各有额外收益。' if s['passed'] else
                  '尚未同时证实后续噪声校正与分裂各有额外收益。')+'** '
          '这里看的是同样仿真步数内，冻结 72,000 轮策略的整局动作梯度方差。')
    print()
    print('| 主比较 | 原始梯度 | 固定 Adam 分母 |')
    print('|---|---:|---:|')
    for label,k in zip(('已分裂，再加后续噪声校正','已有后续噪声校正，再分裂'),MAIN,strict=True):
        print(f"| {label} | {cell(v[k]['raw'])} | {cell(v[k]['adam'])} |")
    print()
    print('同时扣除当前状态项与后续噪声项，'+
          ('相对每个单项和去掉分裂都有额外收益。' if s['combined'] else
           '尚未证实相对每个单项和去掉分裂都有额外收益。'))
    print()
    print('## 同一份分裂名单')
    print()
    print(f"按[缩减后的方案](FAILURE_OPT_CN.md)，首段 96 个留出双卡批共有 {d['reference']:,} 个独立参照开局、{d['openings']:,} 个候选新开局，选中 {sel:,} 个副本。每个参照局平均 {d['C']:.3f} 步。额外步数平摊到每个候选新开局为 {d['D']:.3f} 步。")
    print()
    print('N 保留原始优势，B 扣当前状态能预见的误差，H 扣后续动作噪声带来的误差，BH 把两项都扣掉。后缀 0 表示不分裂，1 表示分裂。每列以相同尺度下 N0 为 100，越低越好。')
    print()
    print('| 方案 | 原始梯度，不分裂 | 原始梯度，分裂 | 固定 Adam 分母，不分裂 | 固定 Adam 分母，分裂 |')
    print('|---|---:|---:|---:|---:|')
    for name in NAMES:
        print('| '+name+' | '+' | '.join(f"{100*cost[name+t][i]/cost['N0'][i]:.4f}" for i in (0,1) for t in '01')+' |')
    print()
    print('## 32 项同时区间')
    print()
    print('以下差值都除以相同尺度的 N0。负值表示改善。交互项为加上后续噪声校正后，分裂相对于不分裂的差值变化。负值表示互补，正值表示分裂的额外收益变小。')
    print()
    labels={'delta_H':'(H1−H0)−(N1−N0)','delta_BH':'(BH1−BH0)−(B1−B0)'}
    print('| 比较 | 原始梯度 | 固定 Adam 分母 |')
    print('|---|---:|---:|')
    for key in TESTS:
        print('| '+labels.get(key,key.replace('-','−'))+' | '+' | '.join(cell(v[key][k]) for k in AXES)+' |')
    print()
    print(f"只使用首个留出段，段内按双卡批配对重抽 10,000 次。{s['defined']} 项可计算区间，95% 同时区间临界倍数 {s['critical']:.5f}。主比较和合用判断分别要求组内每一项原始上端小于零且固定 Adam 分母下端不大于零。退化项不作判定。")
    print()
    print('## 为什么校正会改变分裂收益')
    print()
    print('分裂多花的步数不变。若单路方差变小，这些步数原先能换到的收益也变小。同时，校正可能使两路的梯度更接近，影响多走一路能省下的方差。下表两项相加等于交互项。')
    print()
    print('| 比较 | 尺度 | 单路方差改变带来的成本差 | 两路节省量改变带来的代价差 | 合计 |')
    print('|---|---|---:|---:|---:|')
    for k in labels:
        for i,a in enumerate(AXES):
            t,r=[100.*z[i] for z in d['components'][k]]
            total=100.*v[k][a]['value']
            assert abs(t+r-total)<1.e-9
            title='原始' if i==0 else '固定分母'
            print(f'| {labels[k]} | {title} | {t:+.5f}% | {r:+.5f}% | {total:+.5f}% |')
    print()
    print('## 拟合、时序和核对')
    print()
    b,h=f['fit']['state'],f['fit']['noise']
    print(f"前 96 批另有 {sum(t['reference'] for t in f['records']):,} 个参照开局、{b['steps']:,} 步。两项单独拟合，B 保留 {b['used']} 列，H 保留 {h['used']} 列，八个输出共用同一矩阵。系数在留出采集前锁定。BH 保留两个向量的交叉项。")
    print()
    print('按动作前信息预测八个方向的系数。在同一局、同一个 32 步段内，只把未来噪声带回更早动作。共同前缀上的相同噪声在两路之差中相消，分裂后的噪声仍能传到分裂前的优势。下表核对八维系数平方和与其在实际标准噪声上投影的平方和。参照局按开局权重的平方加权。入选两路从分裂动作算起，每路按半个开局权重的平方加权。它们只检查噪声尺度，不代替含前缀的实测梯度。')
    print()
    print('| 位置 | 系数平方和 | 投影平方和 | 实测除以预期 |')
    print('|---|---:|---:|---:|')
    for k,title in [('ref','独立参照'),('pair','入选两路')]:
        x=d['energy'][k]
        a,z=x['expected'],x['observed']
        assert a>=0 and z>=0
        ratio='未定义' if a==0 else f'{z/a:.6f}'
        print(f'| {title} | {a:.6g} | {z:.6g} | {ratio} |')
    print()
    print(f"短测带符号反传误差最大 {p['max_gap']:.6g}，得分递推检查误差最大 {np.max([r['trace_checks'] for r in p['records']]):.6g}。正式拟合逐行内积收缩误差最大 {q['max_contraction']:.6g}。")
    print()
    print('本次只检验固定策略、整段标准化之前的动作梯度。区间未计入不同开局间的协方差和重新训练的波动。标准化、PPO 截断和多轮更新会改变比较，不能据此断言实训成功率改善。')
    print()
    print(' · '.join(f'[{label} {sig[k][:8]}](future76{k}.json)' for k,label in
                     (('pilot','短测'),('fit','拟合'),('formal','留出'))))
    print()
    print('[方案](FUTURE_CREDIT_CN.md) · [拟合](future_fit.py) · [递推](future_trace.py) · [两路交叉项](future_cross.py) · [复算](future_report.py) · [联合区间](future_stats.py)')


if __name__=='__main__':
    render(*validate(Path(sys.argv[1])))
