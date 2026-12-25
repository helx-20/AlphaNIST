"""Three within-batch comparisons to the corpus-uniform proposal under different reset histories."""
import json,sys
from pathlib import Path
import numpy as np
from proposal_draw import OLD,NEW,evidence
from proposal_uniform_stats import TAGS,AXES,old_row,describe,analyze
from stream_note import match,digest

GATE='4f48573e8a609015b24c535b7f6a69519e93d16263a063c0c59da34b700273da'
LABELS=('原风险表留出一','原风险表留出二','十档表实采')
SCALE=('原始梯度','固定 Adam 分母')


def verify(d,a,source):
    assert d['mode']=='formal' and d['gate']==a['gate']==GATE
    assert d['source']==source and d['policy']==a['policy']
    assert d['old']==a['original']==OLD and d['new']==a['actual']==NEW
    assert a['count']==288 and a['mode']=='formal' and a['backward']=='highest'
    t=np.asarray(d['totals'])
    assert t.shape==(288,7) and np.isfinite(t).all()
    np.testing.assert_array_equal(t[:,:4],np.array(a['measure'])[:,:4])
    m=d['reference']
    n=m['n']
    assert n==a['detail']['reference']==int(t[:,0].sum())
    assert 0<m['ess']<=n and d['minimum']>=.5 and d['maximum']>=1.
    assert 1.<=m['inverse_max']<=1./d['minimum']+1.e-11
    assert 1.<=m['r_max']<=d['maximum']+1.e-11
    assert 0.<m['mass']<=m['inverse_max'] and n*m['mass']<=m['inverse_max']*m['ess']+1.e-7
    assert len(m['contributions'])==3
    for j,row in enumerate(m['contributions']):
        assert row['sum']>0. and 0<=row['negative']<n
        assert 0.<row['max']<=row['abs'] and row['abs']+1.e-7>=row['sum']
        np.testing.assert_allclose([t[:,4+j].sum(),row['max']/row['abs'],row['max']/row['sum']],
                                   [row['sum'],row['max_share'],row['max_net']],rtol=1.e-10)
    return t


def inspect(root):
    gate=evidence(root/'moment76both.json',GATE)
    path=root/'proposal76formal.json'
    fresh=json.loads(path.read_bytes())
    data=json.loads((root/'uniform76formal.json').read_bytes())
    old={k:old_row(gate['data'][k]) for k in TAGS[:2]}
    old['direct']=verify(data,fresh,digest(path))
    for k in TAGS[:2]:
        src=gate['data'][k]
        check=evidence(root/src['file'],src['sha'])
        assert check['count']==288 and check['mode']=='formal'
        assert {r['rng'] for r in check['records']}.isdisjoint(r['rng'] for r in fresh['records'])
    match({k:describe(v) for k,v in old.items()},data['summary'])
    match(analyze(old),data['stats'])
    return data


def cell(t):
    x,y=t['joint']
    return f"{t['value']:+.3%} [{x:+.3%}, {y:+.3%}]"


def render(d):
    s=d['stats']
    lines=['# 不分裂时，十档初态表与全库均匀的比较','',
           '在第 72,000 轮冻结策略下，三批都将相同开局分别换算到十档表与均匀表。每项为十档成本除以均匀成本再减一，负值表示同等仿真步数下十档的策略梯度方差较低。','']
    if s['valid']:
        a=s['rows']['direct']
        for axis,label in zip(AXES,SCALE,strict=True):
            lo,hi=a[axis]['joint']
            text='支持十档较低' if hi<0 else '支持十档较高' if lo>0 else '未分出方向'
            lines.append(f"十档实采再换算到均匀，{label}的差为 **{cell(a[axis])}**，{text}。")
        lines.extend(['','| 采样来源 | 参照开局 | 原始梯度及同时区间 | 固定 Adam 分母及同时区间 |',
                      '|---|---:|---:|---:|'])
        for k,label in zip(TAGS,LABELS,strict=True):
            v=s['rows'][k]
            lines.append(f"| {label} | {d['summary'][k]['n']:,} | {cell(v['raw'])} | {cell(v['adam'])} |")
        lines.extend(['',f"三批分别重抽，批内配对，三段各抽回 96 个双卡批。每次重新计算均匀分母，10,000 次，种子 {s['seed']}，六项同时 95% 区间临界倍数 {s['critical']:.5f}。"])
    else:
        lines.append('重抽结果不满足非退化和正分母要求，本次不判方向。')
    lines.extend(['','## 哪一部分发生了变化','',
                  '成本等于平均步数乘整局中心化梯度的二阶矩。两列二阶矩的单位不同，不能相加。','',
                  '| 来源 | 换算目标 | 平均步数 | 原始二阶矩 | 固定分母二阶矩 |',
                  '|---|---|---:|---:|---:|'])
    for k,label in zip(TAGS,LABELS,strict=True):
        for row,kind in zip(d['summary'][k]['means'],('十档','全库均匀'),strict=True):
            lines.append(f"| {label} | {kind} | {row[0]:.3f} | {row[1]:,.2f} | {row[2]:.6g} |")
    r=d['reference']
    lines.extend(['','## 十档实采的反向换算','',
        r'令 $r=Nq$，$N=262144$。一局长度 $T$ 对均匀表的贡献为 $T/r$，已含 $(p/q)^2$ 的二阶矩 $V_i$ 对均匀表的贡献为 $rV_i$。均匀底座限制的是 $1/r$，不限制 $rV_i$ 的极值。','',
        f"样本中 $1/r$ 最大 {r['inverse_max']:.3f}，$r$ 最大 {r['r_max']:.3f}。$1/r$ 的均值 {r['mass']:.5f}，有效样本数 {r['ess']:,.0f}。",'',
        '| 贡献项 | 最大单局绝对值 | 占绝对值之和 | 负值局数 |','|---|---:|---:|---:|'])
    for k,v in zip(('步数','原始梯度二阶矩','固定分母二阶矩'),r['contributions'],strict=True):
        lines.append(f"| {k} | {v['max']:,.6g} | {v['max_share']:.4%} | {v['negative']:,} |")
    lines.extend(['','两批原风险表数据参与过是否实采十档的判断。第三批为新的仿真，保持十档抽样时的重置历史，均匀项由同批换算得到。尚未直接采集均匀表组。区间不涵盖换表改变条件分布、共享中心、反传精度或重新训练的影响。','',
        '[实际换表和分裂](PROPOSAL_SPLIT_RESULT_CN.md) · [参照批汇总](uniform76formal.json) · [两批留出](moment76both.json) · [计算](proposal_uniform_stats.py)'])
    return '\n'.join(lines)


if __name__=='__main__':
    print(render(inspect(Path(sys.argv[1]))))
