"""Validate each paired timing cohort and rebuild the ten simultaneous comparisons."""
from pathlib import Path
import json,sys
import numpy as np
from stream_note import digest,match,interval,pct,fraction,cell,CATEGORIES,TASKS
from stream_stats import normalize,tag,AGES,METRICS,GROUPS
from stream_order import END,FIRST,STOP
from cadence_report import CENTER,CODE,FITTED,FORMAL,signed_record,CLOCK,CHECK
from cadence_stats import PAIRS,PHASE,NAMES,attribute,inference


LABEL=('原 8 步','错开 4 步','每 4 步','每 2 步','不分裂')


def verify(z):
    pilot=z['mode']=='pilot'
    assert z['mode'] in ('pilot','formal') and z['count']==(4 if pilot else 288)
    assert z['version']==CODE and z['decision']==z['head']==FITTED and z['early']==32
    assert z['checks']==len(CHECK) and z['center']['sha']==CENTER
    assert z['times']==list(CLOCK) and z['window']==[FIRST,STOP] and z['horizon']==END
    assert tuple(z['arms'])==NAMES
    d=z['detail']
    assert tuple(d['groups'])==GROUPS and tuple(d['ages'])==AGES and tuple(d['phase'])==PHASE
    assert d['parts']==['suffix','prefix','cross']
    records=z['records']
    ids=list(range(16910,16914)) if pilot else [t for _,n in FORMAL for t in range(n,n+96)]
    assert [(v['index'],v['rank']) for v in records]==[(t,j) for t in ids for j in (0,1)]
    for key in ('initial','rng','file'):
        assert len({r[key] for r in records})==len(records)
    for k,h in [('reference','reference'),('openings','new'),('union','union'),('quota_bound','quota')]:
        assert d[k]==sum(r[h] for r in records)
    assert 0<d['quota_bound']<=len(records)*16*len(CLOCK)
    assert d['nominal']==128*len(records)
    data=np.array(z['measure'])
    assert data.shape==(len(ids),17)
    y=normalize(data.sum(0))
    np.testing.assert_allclose(y,d['mean'],rtol=1.e-9,atol=1.e-10)
    assert np.isfinite(y).all() and y[0]>0
    for j in range(len(ids)):
        for col,k in [(0,'reference'),(4,'new')]:
            assert data[j,col]==sum(u[k] for u in records[j*2:j*2+2])
    entries=d['schedules']
    diag=np.diag(d['overlap'])
    parts={'by_phase':len(PHASE),'by_task':len(TASKS),'by_age':len(AGES)-1}
    for i,m in enumerate(NAMES):
        s=entries[m]
        assert s['n']+s['short']+s['blocked']==s['capacity']<=s['nominal']==d['nominal']
        assert s['capacity']==sum(t['capacity'][i] for t in records)
        assert all(t['counts'][i]<=t['capacity'][i]<=128 for t in records)
        ms=np.asarray([t['ms'][i] for t in records])
        assert np.isfinite(ms).all() and (ms>0.).all() and s['checks']==(8,8,16,32)[i]
        np.testing.assert_allclose([ms.sum(),ms.mean(),ms.mean()/s['checks']],
                                   [s['ms'],s['ms_per_64'],s['ms_per_check']])
        np.testing.assert_allclose(np.quantile(ms,[.1,.5,.9]),s['ms_range'])
        assert s['n']==diag[i]==sum(t['counts'][i] for t in records)
        np.testing.assert_allclose(np.array(s['real'])/d['openings'],y[3+3*i:6+3*i])
        for key,n in parts.items():
            assert len(s[key])==n and sum(u['n'] for u in s[key])==s['n']
            for v in ('steps','real','pred','parts'):
                np.testing.assert_allclose(np.sum([q[v] for q in s[key]],0),s[v],rtol=1.e-9,atol=1.e-5)
            for k,r in enumerate(s[key]):
                assert r['real'][0]==sum(r['steps'])/2
                np.testing.assert_allclose(np.sum(r['parts'],1),r['real'][1:],rtol=1.e-9,atol=1.e-6)
                if key=='by_phase' and PHASE[k]%(8,8,4,2)[i]!=(0,4,0,0)[i]:
                    assert r['n']==0
                if key=='by_phase' and k==0:
                    np.testing.assert_allclose(np.array(r['parts'])[:,1:],0,atol=1.e-6)
    for i,j in PAIRS:
        delta=d['changes'][tag(NAMES,i,j)]
        for key in parts:
            b=np.array([[v['real'] for v in entries[m][key]] for m in NAMES])
            match(delta[key],attribute(y,i,j,(b[i]-(b[j] if j>=0 else 0.))/d['openings']))
        if j>=0:
            a=np.array(delta['movement'])
            assert a.shape==(5,8) and a[0,0]==d['overlap'][i][j]==d['overlap'][j][i]
            np.testing.assert_array_equal(a[0,2:5],a[0,5:])
            np.testing.assert_array_equal(a[:3,0],a[:3,1])
            assert a[3,1]==a[4,0]==0 and a[:,0].sum()==diag[i] and a[:,1].sum()==diag[j]
            match(delta['by_group'],attribute(y,i,j,(a[:,2:5]-a[:,5:])/d['openings']))
    if pilot:
        assert z['max_gap']<.001 and z['stats'] is None
        look={(r['index'],r['rank']):r for r in records}
        for u in z['proofs']:
            r=look[u['index'],u['rank']]
            assert u['gpu']==r['gpu'] and signed_record({k:v for k,v in u.items() if k not in ('index','rank','gpu')},r)==u
        assert len({(g['index'],g['rank'],g['t']) for g in z['proofs']})==len(z['proofs'])
        assert {(g['index'],g['rank']) for g in z['proofs'] if not g['both_zero']}==set(look)
        assert max(g['full_relative'] for g in z['proofs'] if not g['both_zero'])==z['max_gap']
    else:
        stats=inference(data.reshape(3,96,17))
        match(stats,z['stats'])
        assert stats['family']==10 and stats['seed']==79251225
    return d


def render(z,pilot):
    d=verify(z)
    v=verify(pilot)
    s=z['stats']
    table=d['schedules']
    mean=d['mean']
    def ci(i,j,m='raw'):
        return interval(s['scales'].get(m,{}).get('differences',{}).get(tag(NAMES,i,j),{}))
    print('# 把分裂检查从 8 步一次加密到 4 步或 2 步')
    print()
    if s['viable'] is None:
        print('有指标无法构成有效区间，本轮不作通过判断。')
    elif s['viable']:
        print('**通过预先约定的三项比较和固定分母复核的检查频率为'+
              '、'.join(LABEL[NAMES.index(k)] for k in s['viable'])+'。**')
    else:
        print('**每 4 步和每 2 步都未通过预先约定的全部比较。**')
    print()
    print(f"与原 8 步时钟相比，每 4 步的净变化为 {ci(2,0)}，每 2 步为 {ci(3,0)}。"
          f"将 8 步时钟推迟 4 步，净变化为 {ci(1,0)}。负数表示同样模拟步数下方差更低。")
    print()
    print('两条密集时钟分别要同时优于不分裂、原 8 步和错开 4 步，在固定 Adam 分母下也不能有任一方向显著变差。'
          '只检验冻结策略下按独立开局折算的策略梯度，无法由此确定训练成功率或耗时的变化。')
    print()
    print('## 同一批开局上的十项比较')
    print()
    print('各差值都除以不分裂组的方差指标，百分数可直接相减。每列分别以十项为一组构造 95% 同时区间。'
          '每段各 96 个双卡批，段内重抽双卡批 10,000 次，各方案和两套度量共用索引，逐次重算分子、分母和乘积。')
    print()
    print('|左组减右组|原始梯度|固定 Adam 分母|')
    print('|---|---:|---:|')
    for i,j in PAIRS:
        print(f'|{LABEL[i]} − {LABEL[j]}|{ci(i,j)}|{ci(i,j,"adam")}|')
    print()
    print('## 同样的名额是否花在同样的地方')
    print()
    print(f"冻结第 72,000 轮策略和原分裂头，每局从第 32 步至 128 步有资格入选，仍用预计节省减去时长代价排序。"
          f"正式 288 个双卡批，共有 {d['openings']:,} 个候选新开局，{d['reference']:,} 个参照新开局，"
          f"每组最多 {d['nominal']:,} 份。合并同批同一原道在同一时刻的重复申请后实测 {d['union']:,} 份。")
    print()
    print('|检查时钟|重置数允许|候选不足|非正分未取|实际份数|实际副本步数|平均副本步数|额外成本 D/C|节省 G/V|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for i,m in enumerate(NAMES):
        row=table[m]
        n=row['n']
        steps=row['steps'][1]
        print(f"|{LABEL[i]}|{row['capacity']:,}|{row['short']:,}|{row['blocked']:,}|{n:,}|{steps:,}|"
              f"{cell(fraction(steps,n))}|{pct(fraction(mean[3+i*3],mean[0]))}|{pct(fraction(mean[4+i*3],mean[1]))}|")
    print()
    print('每卡每 64 步的总上限为 128 份，单次还受刚重置数的一半限制。表内实际步数仅计副本直到首次终止，'
          '净变化按 $(1+D/C)(1-G/V)-1$ 计算，额外成本 D 用原道和副本剩余步数的均值降低波动，'
          '分摊到所有候选新开局。V 与 C 分别用参照开局估计原始梯度方差和长度。')
    print()
    print('|左组减右组|同刻选中|左组更早|左组更晚|仅左组|仅右组|同一局改时机的贡献|换开局的贡献|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for i,j in PAIRS:
        if j<0:
            continue
        r=d['changes'][tag(NAMES,i,j)]
        a=np.asarray(r['movement'])
        pieces=r['by_group']['raw']
        timing=pct(sum(pieces[1:3])) if pieces else '未定义'
        swap=pct(sum(pieces[3:])) if pieces else '未定义'
        print(f'|{LABEL[i]} − {LABEL[j]}|'+'|'.join(f'{int(u):,}' for u in np.max(a[:,:2],axis=1))+f'|{timing}|{swap}|')
    print()
    print('按同卡批、原道、出生时刻配对。最后两列用两组成本和节省量的中点展开乘积差，按来源精确相加。'
          '同一时刻的实测量逐项抵消。分项仅作描述。')
    print()
    print('## 额外打分用时')
    print()
    print('|时钟|每 64 步检查次数|单次均值（毫秒）|每 64 步合计均值（毫秒）|合计第 10 / 50 / 90 百分位|')
    print('|---|---:|---:|---:|---:|')
    for i,m in enumerate(NAMES):
        r=table[m]
        print(f"|{LABEL[i]}|{r['checks']}|{r['ms_per_check']:.3f}|{r['ms_per_64']:.3f}|"+
              ' / '.join(f"{u:.3f}" for u in r['ms_range'])+'|')
    print()
    print('每卡使用同一份 CUDA 事件时间，按四个时钟各自累加。计入提取特征、价值网络、分裂头和算分。'
          '不计排序、审计、物理仿真或训练更新。上述测量不能直接换算为训练用时。')
    print()
    print('## 数据核验')
    print()
    print(f"短测四个双卡批单独保留，真实副本 {v['union']:,} 份。整批反传对逐条求和的最大相对误差 "
          f"{pilot['max_gap']:.3g}，逐条双零 {sum(g['both_zero'] for g in pilot['proofs'])} 次。"
          f"正式组只核计数、随机流和路径记录，段内前缀优势误差最大 {z['max_copy']:.3g}。")
    print()
    print('[方案](CADENCE_CN.md) · [时钟](cadence_order.py) · [逐次复核](cadence_check.py) · '
          '[区间](cadence_stats.py) · [短测](cadence79pilot.json) · [正式](cadence79formal.json)')


def run(root):
    pilot=root/'cadence79pilot.json'
    z=json.loads((root/'cadence79formal.json').read_bytes())
    assert z['mode']=='formal' and digest(pilot)==z['trial']
    p=json.loads(pilot.read_bytes())
    assert p['mode']=='pilot' and p['trial'] is None
    for key in ('policy','head','pin','risk','table','nets','fit','material','center','decision','version'):
        assert z[key]==p[key]
    assert not {r['rng'] for r in z['records']}&{r['rng'] for r in p['records']}
    render(z,p)


if __name__=='__main__':
    run(Path(sys.argv[1]))
