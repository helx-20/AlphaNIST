"""Validate the training lock and rederive every joint control contrast from the paired blocks."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from control_stats import TESTS,MAIN,AXES,NAMES,COUNT,REPS,SEED,describe
from control_fit import WIDTH,PENALTY,CUTOFF
from control_report import CODE,NEW,MODEL,CENTER

INDEX={'pilot':(25910,4),'fit':(25100,96),'formal':(25100,192)}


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
        b=(folder/f'control76{stage}.json').read_bytes()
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
        check_fit(x['fit'],records[:192])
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
    assert s['family']==28 and s['draws']==REPS and s['seed']==SEED
    assert list(s['values'])==list(TESTS) and 0<s['defined']<=28
    compare(y,describe(u,f['fit'],True))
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
    fit=f['fit']
    rows=q['records'][192:]
    sel=sum(v['copies'] for v in rows)
    old=d['costs']
    v=s['values']
    print('# 动作前能预见的优势误差与分裂的额外收益')
    print()
    print('**'+('状态校正与分裂各有额外收益。' if s['passed'] else
                  '尚未同时证实状态校正与分裂各有额外收益。')+'** '+
          '结论限于固定的 72,000 轮策略和相同仿真步数下的整局梯度估计。')
    print()
    names=['保留分裂时加状态校正','保留分裂时用状态校正替代最优常数','有状态校正时再分裂']
    for title,k in zip(names,MAIN,strict=True):
        print(f"- {title}，原始梯度 {cell(v[k]['raw'])}，固定 Adam 分母 {cell(v[k]['adam'])}。")
    print()
    print(f"交互项在原始尺度{direction(v['interaction']['raw'])}，固定 Adam 分母尺度{direction(v['interaction']['adam'])}。负值表示加入状态校正后，分裂节省的绝对量更大。")
    print()
    print('## 同一批开局的对照')
    print()
    print(f"按[缩减后的方案](FAILURE_OPT_CN.md)，首段 96 个留出双卡批共有 {d['reference']:,} 个独立参照开局、{d['openings']:,} 个候选开局，选中 {sel:,} 个副本。参照每局平均 {d['C']:.3f} 步，副本平均摊到每个候选开局 {d['D']:.3f} 步。")
    print()
    print('N 保留原始优势。M 减拟合批的加权优势均值。K 减使整局原始方差最小的拟合常数。B 用含截距的状态校正。0 为不分裂，1 为同一份分裂名单。下表每列以该尺度的 N0 为 100，越小越好。')
    print()
    print('| 方案 | 原始梯度，不分裂 | 原始梯度，分裂 | 固定 Adam 分母，不分裂 | 固定 Adam 分母，分裂 |')
    print('|---|---:|---:|---:|---:|')
    for name in NAMES:
        print('| '+name+' | '+' | '.join(f"{100*old[name+t][i]/old['N0'][i]:.4f}" for i in (0,1) for t in '01')+' |')
    print()
    print('## 28 项同时区间')
    print()
    print('以十档开局表、无校正且不分裂的 N0 为分母，负值表示改善。末行单独用反向折算的全库均匀开局、无校正且不分裂为分母。该折算不重建均匀表下的入选名单。')
    print()
    print('| 比较 | 原始梯度 | 固定 Adam 分母 |')
    print('|---|---:|---:|')
    for key in TESTS:
        label={'interaction':'(B1−B0)−(N1−N0)','B1-uniform':'B1 相对均匀开局'}.get(key,key.replace('-','−'))
        print('| '+label+' | '+' | '.join(cell(v[key][k]) for k in AXES)+' |')
    print()
    print(f"在首个留出段内按双卡批重抽 10,000 次，两种尺度共用编号。{s['defined']} 项可计算区间，95% 同时区间的临界倍数为 {s['critical']:.5f}。三项主比较都要求原始上端小于零且固定 Adam 分母下端不大于零。区间退化则不作判定。")
    print()
    print('## 拟合和交叉项核查')
    print()
    print(f"先用另 96 批的 {sum(t['reference'] for t in f['records']):,} 个参照开局、{fit['steps']:,} 步拟合并固定参数。保留 {fit['used']}/{fit['rows']} 列。M 为 {fit['weighted']:.7g}，K 为 {fit['constant']:.7g}，忽略跨步和整局中心时的单步加权常数为 {fit['one_step']:.7g}。")
    print()
    print(f"扣除共同常量后，K 和 B 的拟合目标分别为 {fit['constant_loss']:.7g} 和 {fit['loss']:.7g}，B 包含正则项。该拟合值不能用来代替留出结果。")
    print()
    print('每项使用原始尺度的独立参照方差作分母。表中差值为完整校正向量平方减逐步平方和，含跨步及两路之间的交叉项。理论均值为零，实测保留这些项。单位常数取 1，与 K 的取值不同。')
    print()
    print('| 校正向量 | 完整平方 | 逐步平方和 | 差值 |')
    print('|---|---:|---:|---:|')
    for tag,title in [('ref','参照整局'),('pair','两路之差的一半')]:
        item=d['diagonal'][tag]
        for i,kind in enumerate(['单位常数','状态校正']):
            full,step=[item[key][i]/d['V'][0][0] for key in ('actual','diagonal')]
            gap=item['difference'][i]
            assert np.isclose(gap,full-step,rtol=1.e-10,atol=1.e-12)
            print(f'| {title}，{kind} | {full:.6g} | {step:.6g} | {gap:+.6g} |')
    print()
    print('## 范围')
    print()
    print(f"短测带符号反传最大相对误差 {p['max_gap']:.6g}，正式拟合的逐行内积收缩误差最大 {q['max_contraction']:.6g}。短测的模拟系数只用于检查。所有动作和输入特征均断开梯度，两路共享前缀的校正相消，原 GAE 的前缀影响保留。")
    print()
    print('整局比较考察冻结策略的动作梯度。训练中优势标准化、裁剪、价值和熵的梯度及 Adam 多次更新都可能改变效果。区间不包含重训波动，也没有计入不同开局间的协方差、执行时间或成功率。')
    print()
    print(' · '.join(f'[{label} {sig[k][:8]}](control76{k}.json)' for k,label in
                     (('pilot','短测'),('fit','拟合'),('formal','留出'))))
    print()
    print('[方案](FORK_BASELINE_CN.md) · [拟合](control_fit.py) · [逐步梯度](control_rows.py) · [两路交叉项](control_cross.py) · [复算](control_report.py) · [联合区间](control_stats.py)')


if __name__=='__main__':
    render(*validate(Path(sys.argv[1])))
