"""A retrospective comparison of eleven data distributions. All counts are from raw-noise trials."""
from pathlib import Path
import numpy as np

from dense_stage_note import read
from eleven_stats import METHODS,AGES,SEED,PAIRS,N,inputs,gap_ranges,differences

HERE = Path(__file__).resolve().parent
LABEL = {'P':'原库','M':'加一倍','MR':'加一倍，提前八步重开',
         'C':'超力计三倍','CR':'超力计三倍，提前八步重开',
         'V':'扩大初态覆盖','VR':'扩大覆盖，提前八步重开',
         'D':'加七倍','DR':'加七倍，提前八步重开','F':'加七倍，提前四步重开','A':'加七倍，调整重开时点'}
TASKS = ('大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45')


def verify(d):
    assert (d['seed'],d['family'],d['trials'],d['slots'],d['draws'])==(SEED,55,N,37530,5000)
    assert tuple(d['methods'])==METHODS and tuple(d['ages'])==AGES
    assert tuple(d['classes'])==('success','safety','timeout')
    assert d['critical']>0
    c = np.array(d['counts'])
    assert c.shape==(3,5,8,11) and c.dtype.kind in 'iu'
    assert c.min()>=0 and (c.sum(0)==N//5).all()
    avg = c[0].sum(0).mean(0)*100/N
    np.testing.assert_allclose([d['average'][m] for m in METHODS],avg,rtol=0,atol=1.e-11)
    for p,v in differences(avg).items():
        r = d['items'][p]
        assert r['se']>0
        np.testing.assert_allclose([v],r['pp'],rtol=0,atol=1.e-11)
        np.testing.assert_allclose(r['joint'],r['pp']+np.array([-1.,1.])*r['se']*d['critical'],rtol=0,atol=1.e-11)
    assert gap_ranges(d['average'],d['items'])==d['gaps'] and d['gaps'] is not None
    return c


def verified():
    d = read(HERE/'eleven97.json')
    c = verify(d)
    files,seen = set(),{}
    for j,a in enumerate(AGES):
        for prefix,module in inputs(a):
            name = f'{prefix}Point{a}.json'
            files.add(name)
            u = read(HERE/name,d['inputs'][name])
            assert u['at']==1000*a
            assert [u['order'][0],u['training'][u['order'][0]]['sha']]==d['start']
            codes = module.codes(a) if prefix=='seven' else module.CODES
            for m,label in zip(codes,u['order'][1:],strict=True):
                if m=='PR':
                    continue
                t = u['totals'][label]
                assert label==seen.setdefault((m,a),label)
                assert d['models'][label]==u['training'][label]['sha']
                np.testing.assert_array_equal(c[:,:,j,METHODS.index(m)],[t[f] for f in ('by_task','safety','timeout')])
    assert set(seen)=={(m,a) for m in METHODS for a in AGES}
    assert set(seen.values())==set(d['models']) and files==set(d['inputs'])
    return d,c


def ranked(d):
    return sorted(METHODS,key=lambda m:-d['average'][m])


def note(d,c):
    order = ranked(d)
    best = [m for m in order if not d['gaps'][m]['excluded_by']]
    n = c.sum(1)
    lead = order[0]
    p = METHODS.index('P')
    def dist(m):
        v = d['gaps'][m]
        return [z*(N/100) for z in v['joint']]
    fmt = lambda z: f'{z:,.3f}'.rstrip('0').rstrip('.')
    top = n[0,:,METHODS.index(lead)]
    margin = (top-n[0,:,p]).mean()
    yield '# 11 种数据方案在第 85–92 千轮的成功率\n'
    yield f'同样从第 84,000 轮出发，每千轮从原始初态测 {N:,} 局，使用各模型原有的推理噪声。八点均值最高为 **{d["average"][lead]:.4f}%**，对应 {lead}（{LABEL[lead]}），每点比原库多成功 {fmt(margin)} 局。'
    yield f'\n55 个差值一起比较，仍可能排在第一的有 **{"、".join(best)}**。是否入列取决于有没有其他组能明确超过它。该结果只涉及已训练模型在这八个时点的平均表现。\n'
    yield '![八点平均失败数和与最佳均值的可能差距](eleven97.png)\n'
    yield '## 同样测 102,400 局，差多少局\n'
    yield '末列估计该方法与候选中真实最佳均值的距离，含自身比较。越小越好。每行独立求所有对手的上下端最大值。区间下端为零，表示尚无充分证据将其排除。\n'
    yield '| 组 | 数据 | 平均成功率 | 平均安全失败 | 平均纯超时 | 比原库多成功 | 距最佳的同时区间（局） |'
    yield '|---|---|---:|---:|---:|---:|---:|'
    for m in order:
        i = METHODS.index(m)
        lo,hi = dist(m)
        _,s,t = n[:,:,i].mean(1)
        delta = (n[0,:,i]-n[0,:,p]).mean()
        yield f'| {m} | {LABEL[m]} | {d["average"][m]:.4f}% | {fmt(s)} | {fmt(t)} | {fmt(delta)} | [{lo:.1f}, {hi:.1f}] |'
    yield '\n加份均在任务内按历史成败分歧分配。超力计三倍只影响加份评分，扩大覆盖和超力加权的总加份量均为一倍。重开只在有合格存档且抽中时发生。[方法表和计算方式](ELEVEN_CN.md)\n'
    yield '## 每千轮各组成功数减原库成功数\n'
    yield '前后窗各取四点等权平均。原库成功数另列。\n'
    yield '| 组 | '+' | '.join(map(str,AGES))+' | 前窗 | 后窗 |'
    yield '|---|'+'---:|'*10
    for m in order:
        row = n[0,:,METHODS.index(m)]-n[0,:,p]
        if m=='P':
            row = n[0,:,p]
        yield '| '+('P 成功数' if m=='P' else m)+' | '+' | '.join(fmt(v) for v in [*row,row[:4].mean(),row[4:].mean()])+' |'
    yield '\n## 平均多成功的局数分布在哪些任务\n'
    yield '以原库为参照，同一行的五项相加得到总体差。逐任务、逐点和四点均差只作描述。\n'
    yield '| 组 | '+' | '.join(TASKS)+' | 合计 |'
    yield '|---|'+'---:|'*6
    for m in order:
        if m=='P':
            continue
        row = (c[0,:,:,METHODS.index(m)]-c[0,:,:,p]).mean(1)
        yield '| '+m+' | '+' | '.join(fmt(v) for v in [*row,row.sum()])+' |'
    yield '\n## 两两比较\n'
    yield '每个差均为左组减右组，正数表示左组平均成功更多。按库和任务分层，以初态槽为单位共同重抽 5,000 次。下列 55 项共用 95% 同时区间，临界倍数为 '+f'{d["critical"]:.5f}。\n'
    yield '| 组别 | 平均局数差 | 成功率差（百分点） | 同时区间（百分点） |'
    yield '|---|---:|---:|---:|'
    for i,l in enumerate(order):
        for r in order[i+1:]:
            key = l+'_'+r
            direct = key in d['items']
            row = d['items'][key if direct else r+'_'+l]
            lo,hi = row['joint'] if direct else [-v for v in reversed(row['joint'])]
            delta = (n[0,:,METHODS.index(l)]-n[0,:,METHODS.index(r)]).mean()
            assert np.isclose(delta*100/N,row['pp']*(1 if direct else -1))
            yield f'| {l} − {r} | {fmt(delta)} | {delta*100/N:+.4f} | [{lo:+.4f}, {hi:+.4f}] |'
    yield '\n这是看过部分结果后做的横向汇总。所有区间只反映固定模型的评测抽样误差，不包含训练随机性、搜索和选模误差。原试验各自的判据不变。七倍组已知的[起始随机流差异](RESTART_INITIAL_CN.md)仍然适用。[计算记录](eleven97.json)'


if __name__=='__main__':
    print('\n'.join(note(*verified())))
