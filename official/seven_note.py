"""Summarize the future-only family, retaining the difference between a level and its change."""
import numpy as np
from seven_panel import HERE,at,codes
from seven_stats import AGES,CODES,SEED,PAIRS,ORDER,contrast,periods,FIRST,LAST
from dense_stage_note import read

N=102400
LABEL={'D':'不重开','DR':'提前八步','F':'提前四步','A':'按结局调整',
       'P':'原库','M':'加一倍','MR':'加一倍并重开'}
NAME={m:f'{m} {v}' for m,v in LABEL.items()}


def verify_report():
    d=read(HERE/'sevenFull97.json')
    assert (d['slots'],d['trials'],d['draws'],d['seed'],d['family'])==(37530,N,5000,SEED,36)
    assert [tuple(v) for v in d['groups']]==list(ORDER)
    counts=np.array(d['counts'])
    assert counts.shape==(3,5,len(ORDER)) and np.all(counts>=0) and np.all(counts.sum(0)==20480)
    x=counts.sum(1)
    sums={key:x[:,j] for j,key in enumerate(ORDER)}
    assert set(d['inputs'])=={f'sevenPoint{a}.json' for a in AGES}
    for a in AGES:
        f=f'sevenPoint{a}.json'
        record=read(HERE/f,d['inputs'][f])
        assert record['at']==a*1000
        for m in codes(a):
            name=at(a,m)[0]
            t=record['totals'][name]
            np.testing.assert_array_equal(counts[:,:,ORDER.index((m,a))],[t[j] for j in ('by_task','safety','timeout')])
            assert sums[m,a][0]==t['success']
    for j,p in contrast(x[0]*100/N).items():
        row=d['items'][j]
        np.testing.assert_allclose(row['pp'],p,atol=2.e-12)
        assert row['joint'] is not None and row['se']>0
        np.testing.assert_allclose(row['joint'],p+d['critical']*row['se']*np.array([-1,1]),atol=2.e-12)
        l,r=row['joint']
        assert row['direction']==('positive' if l>0 else 'negative' if r<0 else 'unresolved')
    for l,r in PAIRS:
        key=l+'_'+r
        good=lambda name:d['items'][key+'_'+name]['direction']=='positive'
        ok=good('all') and good('late')
        assert d['status'][key]==dict(advantage=ok,advantage_grew=ok and good('change'))
        for a in AGES:
            if r not in codes(a):
                continue
            t=np.array(d['transfers'][key][str(a)])
            assert t.shape==(3,3) and np.all(t>=0)
            np.testing.assert_array_equal(t.sum(0),sums[l,a])
            np.testing.assert_array_equal(t.sum(1),sums[r,a])
    return d,sums


def entry(v):
    l,r=v['joint']
    return f"{v['pp']:+.4f} [{l:+.4f}, {r:+.4f}]"


def note(d,sums):
    def name(k):
        return '−'.join(k.split('_'))
    def verdict(k):
        up=d['status'][k]
        return '保持且扩大' if up['advantage_grew'] else '保持' if up['advantage'] else '未确认保持'
    def delta(l,r,ages):
        return np.mean([sums[l,i][0]-sums[r,i][0] for i in ages])
    m,v=min(((m,np.mean([N-sums[m,a][0] for a in LAST])) for m in CODES),key=lambda p:p[1])
    yield '# 加七倍训练库，重开时点的长期对照\n'
    yield f'第 97–100 千轮，加七倍的四组中，{NAME[m]}平均每点失败 {v:,.2f} 次，成功率 {100*(1-v/N):.4f}%。这个排名只描述末四点。\n'
    for l,r in (('F','DR'),('A','DR')):
        key=l+'_'+r
        first,last=(delta(l,r,w) for w in (FIRST,LAST))
        yield f'- {LABEL[l]}相对{LABEL[r]}，首四点平均成功次数差为 {first:+.2f}，末四点为 {last:+.2f}。按登记判据，{verdict(key)}优势。'
    hits=[f'{m} 第 {a} 千轮' for m,a in ORDER if m in CODES and N-sums[m,a][0]<=102]
    yield '\n'+('触及 99.9% 的点有'+'、'.join(hits)+'，需用独立初态确认。' if hits else '新增的 48 次原噪声五库测量均未达到 99.9%。')
    yield '\n[事前方案](SEVEN_RUN_CN.md) · [早期四点](RETRY_CLOCK_RESULT_CN.md) · [逐项汇总](sevenFull97.json)\n'
    yield '![四组失败次数和相对提前八步的配对成功率差](seven97.png)\n'
    yield '## 相同初态和推理条件下的成功率差\n'
    yield '每千轮都从原始初态测 102,400 次。D、DR、F、A 共用给有成有败的起点多分七倍份额的训练库。D 从头走，DR、F 分别从原安全失败前八步、四步重开，A 由同档上次指定重开局的成败在二、四、八步间调整。可重开时按二分之一概率读档。训练参数不变，每四千轮重启时清空存档。\n'
    yield '差值为前组减后组，单位为百分点。首窗是 89–92 千轮，末窗是 97–100 千轮。跨窗变化为末窗减首窗。不计此前第 88 千轮高点。\n'
    for pairs,title in ((PAIRS[:6],'同库十二点'),(PAIRS[6:],'外部对照八点')):
        yield f'### {title}\n'
        if pairs==PAIRS[6:]:
            yield 'P 沿用原库。M 在任务内加一倍，MR 在 M 上加提前八步重开。外部对照没有测第 93–95 千轮，全段平均只取首末两窗。第 96 千轮另列。\n'
        yield '| 比较 | 全段均差 | 末四点均差 | 跨窗变化 | 优势 |'
        yield '|---|---:|---:|---:|---|'
        for l,r in pairs:
            k=l+'_'+r
            yield '| '+' | '.join([name(k)]+[entry(d['items'][k+'_'+s]) for s in ('all','late','change')]+[verdict(k)])+' |'
        yield ''
    yield f"25 个库内任务层等权，以 37,530 个初态为单位配对重抽 5,000 次，同槽各次与各组各轮一同重抽。36 项同时 95% 区间的临界倍数为 {d['critical']:.5f}。仅当全段和末窗下端都为正才称优势保持，跨窗变化下端也为正才称扩大。区间不含训练种子差异。\n"
    yield '## 原噪声失败次数\n'
    yield '| 千轮 | D | DR | F | A | P | M | MR |'
    yield '|---|---:|---:|---:|---:|---:|---:|---:|'
    for a in AGES:
        yield '| '+str(a)+' | '+' | '.join(f'{N-sums[m,a][0]:,}' if (m,a) in sums else '—' for m in LABEL)+' |'
    yield '\n## 哪些结局改变了\n'
    yield '以下为各自比较时窗内的合计，安全失败优先。末两列是前组多出的失败，二者之和与净增成功相反。同编号试次的结局变化不能解释为某个动作的因果效果。\n'
    yield '| 比较 | 挽回 | 丢失 | 净增成功 | 安全失败变化 | 纯超时变化 |'
    yield '|---|---:|---:|---:|---:|---:|'
    for l,r in PAIRS:
        k=l+'_'+r
        t=sum(np.asarray(d['transfers'][k][str(a)]) for a in periods(l,r)['all'])
        save,lose=t[1:,0].sum(),t[0,1:].sum()
        net,safe,time=t.sum(0)-t.sum(1)
        assert net==save-lose==-safe-time
        yield f'| {name(k)} | {save:,} | {lose:,} | {net:+,} | {safe:+,} | {time:+,} |'


if __name__=='__main__':
    print('\n'.join(note(*verify_report())))
