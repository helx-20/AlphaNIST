"""Render the paired late-recovery continuation and audit both phases."""
import json,sys
from hashlib import sha256
from pathlib import Path
import numpy as np
from sustain_stream import STEMS
from sustain_stats import KEYS,WINDOWS,verdict,SEED

ARMS=('P','M','MR','T8','T24')
NAME='sustainFull108.json'


def point(a):
    return f'leadPoint{a}.json' if a<=88 else f'sustainPoint{a}.json'


def read(p,h):
    body=p.read_bytes()
    assert sha256(body).hexdigest()==h
    return json.loads(body)


def verify(root):
    d=json.loads((root/NAME).read_bytes())
    assert d['seed']==SEED==1080824 and d['draws']==5000 and d['slots']==37530 and d['trials']==102400
    assert d['family']==len(d['items'])==20
    ages=range(85,93)
    assert d['groups']==[['start',84]]+[[m,a] for a in ages for m in ARMS]
    assert set(d['inputs'])=={point(a) for a in ages}
    refs=[]
    for a in ages:
        f=point(a)
        q=read(root/f,d['inputs'][f])
        assert q['at']==1000*a
        if a==85:
            refs.append(q['totals'][q['order'][0]])
        assert q['totals'][q['order'][0]]==refs[0]
        refs.extend(q['totals'][n] for n in q['order'][1:])
    for a in (88,92):
        proof=json.loads((root/('leadStream88.json' if a==88 else 'sustainStream92.json')).read_bytes())
        assert len(proof['inputs'])==11 and proof['at']==a*1000
        assert set(proof['rows'])==set(ARMS)
        for f,h in proof['inputs'].items():
            read(root/f,h)

    assert len(refs)==len(d['groups'])
    for j,r in enumerate(refs):
        for k,field in enumerate(('by_task','safety','timeout')):
            assert [group[j] for group in d['counts'][k]]==r[field]
        assert sum(r['by_task'])==r['success']==102400-sum(r['safety'])-sum(r['timeout'])
    assert verdict(d['items'])==d['status']
    return d


def cell(x):
    pair=x['joint']
    ci=f"[{pair[0]:+.4f}, {pair[1]:+.4f}]" if pair else '区间不可估'
    return f"{x['pp']:+.4f} {ci}"


BANDS=['from_start','9_32','33_39','40_55','56_350']


def table(r,m):
    assert r['total']['steps']==1048576000 and r['age'] in (88000,92000) and r['updates']==4000
    assert [z['seed'] for z in r['ranks']]==([80,81] if r['age']==88000 else [82,83])
    steps=np.zeros((5,2),np.int64)
    draws=np.zeros((5,2),np.int64)
    fails=np.zeros((5,2,2),np.int64)
    for row in r['ranks']:
        src=row['recovery']
        q=src['late']
        assert q['bands']==BANDS and q['lead']=={'T8':8,'T24':24}[m]
        x,d,y=(np.asarray(q[k]) for k in ('steps','drawn','fail'))
        assert x.shape==d.shape==(5,5,2) and y.shape==(5,5,2,2)
        assert all(z.dtype.kind in 'iu' and (z>=0).all() for z in (x,d,y))
        assert not d[0,:,1].any() and not x[(3 if m=='T8' else 4):,:,0].any()
        assert x.sum()==row['steps']==524288000 and d[:,:,1].sum()==src['played']
        assert (y.sum(3)<=x).all() and not y[:,:,0,1].any()
        prior=np.array(src['per_group'])
        starts=np.array(src['starts'])
        assert prior.shape==(3,5,5) and starts.shape==(4,5)
        assert starts.sum()==d.sum()+4096
        np.testing.assert_array_equal(d[1:,:,1].sum(0),starts[3])
        np.testing.assert_array_equal(d[1:,:,0].sum(0),starts[2])
        np.testing.assert_array_equal(x[0].sum(1),prior[:2,:,0].sum(0))
        np.testing.assert_array_equal(x[1:].sum((0,2)),prior[2,:,0])
        np.testing.assert_array_equal(y[0].sum(1),prior[:2,:,3:].sum(0))
        np.testing.assert_array_equal(y[1:].sum((0,2)),prior[2,:,3:])
        steps+=x.sum(1)
        draws+=d.sum(1)
        fails+=y.sum(1)
    assert steps.sum()==1048576000
    return steps,draws,fails


def use(root):
    print('\n## 两段练习实际用了哪些数据\n')
    print('第 33 步起的安全失败存档在两组都按 7/8 重开。按原局动作编号，第 33 步起为晚段，下表后两列按每百万仿真步计。')
    print()
    print('| 千轮 | 组 | 段首学习率 | 晚败档抽签次数 | 读档率 | 晚段动作 | 晚段安全失败 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for a in (88,92):
        for m in ('T8','T24'):
            file=STEMS[a][m]+('GrowplainS80U4000.json' if a==88 else 'GrowplainS82U4000.json')
            r=json.loads((root/file).read_bytes())
            assert r['age']==a*1000 and r['reference']['recovery']==STEMS[a][m].lower()
            x,d,y=table(r,m)
            late=d[2:].sum(0)
            scale=1.e6/1048576000
            print(f"| {a-4}–{a} | {m} | {r['initial_lr']:.6g} | {late.sum():,} | {late[1]/late.sum():.2%} | {x[:,1].sum()*scale:,.1f} | {y[:,1,0].sum()*scale:,.2f} |")
    print()
    print('两组继承各自的策略和优化器，第二段起始学习率由第一段自适应调整而来。两组训练超参数和调整规则相同。后段差异累积了从 84 千轮开始的整个学习过程，无法单独归给 88 千轮以后新读入的存档。')


def task_change(d):
    index={tuple(k):j for j,k in enumerate(d['groups'])}
    x=np.asarray(d['counts'])
    assert x.shape==(3,5,len(index)) and np.all(x>=0) and np.all(x.sum(axis=0)==20480)
    print('\n## 同一组对照下，哪些任务同向变化？\n')
    print('每格是四个时点的净成功局数合计，均相对同轮的 MR。每项每窗测 81,920 局。末列把四个时点依次去掉一个，列出余下三点合计的最小值到最大值。去掉一点就可能变号时，不把四点的正负解读为稳定趋势。这张表只作描述，未增加检验项。\n')
    print('| 千轮 | 方案 | 大齿轮 | 16 mm 销 | 12 mm 销 | 8 mm 圆杆 | RJ45 | 前四项合计 | 全部 | 全部去掉任一点 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m in ('T8','T24'):
        for w in ('first','second'):
            ages=WINDOWS[w]
            delta=np.stack([x[:,:,index[m,a]]-x[:,:,index['MR',a]] for a in ages])
            assert delta.shape==(4,3,5) and not delta.sum(axis=1).any()
            per=delta[:,0,:]
            parts=per.sum(axis=0)
            total=int(parts.sum())
            assert total==4*(d['averages'][m][w]-d['averages']['MR'][w])
            left=total-per.sum(axis=1)
            fields=(*parts,parts[:4].sum(),total)
            print(f'| {ages[0]}–{ages[-1]} | {m} | '+' | '.join(f'{v:+d}' for v in fields)+f' | {left.min():+d} 至 {left.max():+d} |')


def render(d):
    assert d['status']==verdict(d['items'])
    by={tuple(k):[sum(group[j] for group in row) for row in d['counts']] for j,k in enumerate(d['groups'])}
    print('# 续到 92 千轮，提前重练晚期失败有帮助吗？\n')
    print('P 从原库开局。M 把一倍额外的开局份数分配给历史上有成有败的初态。MR 在 M 上增加失败前 8 步重练，有效存档按 1/2 读取。对原第 33 步及以后发生的安全失败，T8 把读档概率提到 7/8，T24 再把提前量从 8 步改为 24 步。\n')
    for m in ('T8','T24'):
        s=d['status'][m]
        diff=d['averages'][m]['second']-d['averages']['MR']['second']
        primary='同时超过 MR 和 P' if s['improved'] else '未能确认同时超过 MR 和 P'
        part=d['items'][m+'_MR_change']
        growth={'positive':'差值上升','negative':'差值下降'}.get(part['direction'],'方向未确定')
        print(f"**{m}** 在 89–92 千轮相对 MR 平均每点净成功 {diff:+.2f} 局，{primary}。与前四点相比，成功率差改变 {part['pp']:+.4f} 个百分点，{growth}。\n")
    print('## 每千轮的五库成绩\n')
    print('每个模型每点 102,400 局，从原初态开始，按该模型的原推理噪声评测。括号内为失败次数。\n')
    print('| 千轮 | P | M | MR | T8 | T24 | T8 减 MR（局） | T24 减 MR（局） |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for a in WINDOWS['full']:
        u={m:by[m,a][0] for m in ARMS}
        line=' | '.join(f'{v/102400:.4%}（{102400-v}）' for v in u.values())
        print(f"| {a} | {line} | {u['T8']-u['MR']:+d} | {u['T24']-u['MR']:+d} |")
    best,m,a=min((102400-by[m,a][0],m,a) for m in ('T8','T24') for a in WINDOWS['full'])
    hit='达到' if best<=102 else '未达到'
    print(f'\n两个新方案里单点最高为 {m} 的 {a} 千轮，共失败 {best} 局，{hit} 99.9% 目标。该点在评测后选出，仍需独立验证。')
    print('\n## 成功率差与 95% 同时区间\n')
    print('单位为百分点。正值表示左侧成功率较高。后减前是同一对方法后四点均差减去前四点均差，正值也可能表示落后幅度变小。\n')
    print('| 比较 | 85–88 千轮 | 89–92 千轮 | 后减前 | 八点均值 |')
    print('|---|---:|---:|---:|---:|')
    for k in KEYS:
        l,r=k.split('_')
        x=d['items']
        for w in WINDOWS:
            assert abs((d['averages'][l][w]-d['averages'][r][w])/1024-x[k+'_'+w]['pp'])<1e-10
        assert abs(x[k+'_second']['pp']-x[k+'_first']['pp']-x[k+'_change']['pp'])<1e-10
        print('| '+l+' 减 '+r+' | '+' | '.join(cell(x[k+'_'+w]) for w in ('first','second','change','full'))+' |')
    task_change(d)
    print('\n## 分开看两类失败\n')
    print('| 千轮 | 组 | 平均成功（局） | 安全失败（局） | 纯超时（局） |')
    print('|---|---|---:|---:|---:|')
    for key in ('first','second'):
        ages=WINDOWS[key]
        for m in ARMS:
            row=np.mean([by[m,a] for a in ages],0)
            assert sum(row)==102400 and row[0]==d['averages'][m][key]
            print(f'| {ages[0]}–{ages[-1]} | {m} | '+' | '.join(f'{x:,.2f}' for x in row)+' |')
    print()
    print('按[续训方案](SUSTAIN_CN.md)在每库每任务内按初态槽联合重抽 5,000 次，37,530 个槽，20 项共同计算区间。前段 85–87 千轮已见，前后变化属于探索性分析。每种训练只跑一条轨迹，区间没有覆盖训练种子的波动。')
    print('\n[统计汇总](sustainFull108.json) · [前段首批核对](leadStream88.json) · [后段首批核对](sustainStream92.json)')


if __name__=='__main__':
    root=Path(sys.argv[1])
    render(verify(root))
    use(root)
