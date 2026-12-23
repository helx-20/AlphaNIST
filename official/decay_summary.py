"""Summarize the matched half-life diagnostic from the nine verified endpoints."""
from pathlib import Path

from trials_index import read


ROOT=Path(__file__).parent
STAMP='a5f66cb88df1d270e1be1813abe2e620007d7f6e6b927b2d0a9502f73db88a41'
ARMS={'ordinary':'普通 PPO','history':'半衰期 300','long':'半衰期 900'}
PAIRS=[66,70,72]
COUNT=102400
CASES=['long-history','long-ordinary','history-ordinary']


def effect(a):
    lo,hi=a['interval']
    return f"{a['pp']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def contrast(score,net,estimate):
    row=score['counts'][estimate]
    changes=row['net']
    assert net==changes
    assert [w-l for w,l in zip(row['wins'],row['losses'],strict=True)]==changes
    for k in ('by_task','by_bank'):
        assert len(row[k])==5 and all(len(a)==3 for a in row[k])
        assert [sum(a) for a in zip(*row[k],strict=True)]==changes
    for seed,c in zip(PAIRS,changes,strict=True):
        a=score['intervals'][estimate+str(seed)]['macro']
        assert abs(a['pp']-100*c/COUNT)<1e-9
    combined=score['intervals'][estimate]['macro']
    assert abs(combined['pp']-100*sum(changes)/(3*COUNT))<1e-9
    lo,hi=combined['interval']
    assert -100<=lo<=hi<=100
    return effect(combined),lo,hi


def matched(score):
    total=score['summary']
    assert set(total)==set(ARMS)
    for arm,v in total.items():
        counts=v['per_pair_success']
        assert v['trials']==3*COUNT and len(counts)==3
        assert abs(v['macro']-sum(counts)/(3*COUNT))<1e-11
        assert all(0<=c<=COUNT for c in counts)
    rows=[]
    for case in CASES:
        a,b=case.split('-')
        x,y=[total[k]['per_pair_success'] for k in (a,b)]
        z=[l-r for l,r in zip(x,y,strict=True)]
        span,lo,hi=contrast(score,z,case)
        if case=='long-history':
            sign='long' if min(z)>0 and lo>0 else 'history' if max(z)<0 and hi<0 else 'unresolved'
            assert score['matched_direction']==sign
        net=' | '.join(f'{v:+,}' for v in z)
        rows.append(f'| {ARMS[a]} 减 {ARMS[b]} | {net} | {sum(z):+,} | {span} |')
    return rows


def check_files(plan,score,prefixes):
    assert plan['pairs']==PAIRS and plan['estimates']==CASES
    assert score['plan']==STAMP and len(score['evaluations'])==len(plan['banks'])==5
    assert set(score['training'])==set(plan['stems'])
    used=set()
    for item,bank in zip(score['evaluations'],plan['banks'],strict=True):
        assert all(item[k]==v for k,v in bank.items())
        assert set(item['models'])==set(plan['stems'])
        for key,r in item['models'].items():
            tr=score['training'][key]
            assert tr['model']==r['sha'] and tr['counts']['steps']==plan['steps']==262144000
            if key in plan['reports']:
                assert tr['report']==plan['reports'][key]
            assert r['success']==sum(r['by_task'])==20480-sum(r['safety'])-sum(r['timeout'])
            if item['seed']==8741 and key in plan['reuse']:
                assert r['record']==plan['reuse'][key]['record']
            assert r['record'] not in used
            used.add(r['record'])
    for i,s in enumerate(PAIRS):
        for arm in ARMS:
            key=arm+str(s)
            success=sum(x['models'][key]['success'] for x in score['evaluations'])
            assert success==score['summary'][arm]['per_pair_success'][i]
            ranks=score['training'][key]['ranks']
            assert [r['seed'] for r in ranks]==[s,s+1]
            ordinary=score['training']['ordinary'+str(s)]['ranks']
            for x,y in zip(ranks,ordinary,strict=True):
                assert all(x[k]==y[k] for k in ('seed','initial','bank','material'))
        d=prefixes[s]
        assert d['first']==s and d['plan']==STAMP and d['methods']==['history','long']
        assert [r['seed'] for r in d['workers']]==[s,s+1]
        for rank,x in enumerate(d['workers']):
            records=[score['training'][a+str(s)]['ranks'][rank]['record'] for a in d['methods']]
            assert x['records']==records
            assert x['before_first']['cut']==1950 and x['before_second']['cut']==3550
    for case in CASES:
        l,r=case.split('-')
        q=score['counts'][case]
        for i,s in enumerate(PAIRS):
            for j,b in enumerate(score['evaluations']):
                a=b['models'][l+str(s)]
                c=b['models'][r+str(s)]
                assert q['by_bank'][j][i]==a['success']-c['success']
            for t in range(5):
                def n(k):
                    return sum(b['models'][k+str(s)]['by_task'][t] for b in score['evaluations'])
                assert q['by_task'][t][i]==n(l)-n(r)


def secondary(score):
    out=['## 大齿轮接近抓取','',
         '依据[前两轮观察](MEMORY_CELLS.md)，补跑前单列这一格。以下仍以全部局数为分母，'
         '两项贡献相加等于五任务平均变化。区间按与主表相同的初态槽重抽，端点不能相加。','',
         '| 对照 | 本格每对局数 | 66/67 净增 | 70/71 净增 | 72/73 净增 | 本格贡献（百分点） | 其余贡献（百分点） |',
         '|---|---:|---:|---:|---:|---:|---:|']
    for case in CASES:
        a,b=case.split('-')
        v=score['secondary'][case]
        cells=v['cells']
        assert [r['cell'] for r in cells]==list(range(35))
        assert sum(r['per_pair'] for r in cells)==COUNT
        for r in cells:
            assert [w-l for w,l in zip(r['won'],r['lost'],strict=True)]==r['net']
            assert len(r['net'])==3 and all(0<=w+l<=r['per_pair'] for w,l in zip(r['won'],r['lost']))
        net=[sum(r['net'][i] for r in cells) for i in range(3)]
        assert score['counts'][case]['net']==net
        f=cells[30]
        assert (f['task'],f['tag'])==('gear_mesh_large','start_near_grasped')
        assert abs(v['focus']['pp']-100*sum(f['net'])/(3*COUNT))<1e-10
        assert abs(v['focus']['pp']+v['rest']['pp']-score['intervals'][case]['macro']['pp'])<1e-10
        vals=' | '.join(f'{i:+,}' for i in f['net'])
        out.append(f"| {ARMS[a]} 减 {ARMS[b]} | {f['per_pair']:,} | {vals} | "
                   f"{effect(v['focus'])} | {effect(v['rest'])} |")
    return out


def render(root=ROOT):
    plan,sha=read(root,'decayDesign53')
    assert sha==STAMP
    score,_=read(root,'decayScore53')
    prefixes={s:read(root,'decayPrefix'+str(s))[0] for s in PAIRS}
    check_files(plan,score,prefixes)
    rows=matched(score)
    main=score['intervals']['long-history']['macro']
    meaning={'long':'三对训练都支持 900，平均增益的区间也高于零。',
             'history':'三对训练都支持 300，平均增益的区间也低于零。',
             'unresolved':'未达到预先规定的方向一致条件，无法判断哪种半衰期更好。'}
    text=['# 同一批训练种子上，失败历史要保留多久','',
          f"半衰期从 300 改到 900 次更新，五任务成功率变化为 **{effect(main)} 个百分点**。"
          +meaning[score['matched_direction']],'',
          '按[预设方案](DECAY.md)在原机补齐九个模型。从 53,000 续训 1,000 次，每条训练 262,144,000 步。'
          '沿用原奖励，熵系数为零，训练不限幅。五个已用过的测试库等权，每个模型共测 102,400 局。'
          '采用随机策略，限幅系数 0.9，每局 15 秒，五项任务等权。只统计完成且无安全失败的回合。','',
          '| 训练种子 | 普通 PPO | 半衰期 300 | 半衰期 900 | 900 减 300 及 95% 区间（百分点） |',
          '|---|---:|---:|---:|---:|']
    for i,s in enumerate(PAIRS):
        vals=[score['summary'][k]['per_pair_success'][i] for k in ARMS]
        nums=' | '.join(f'{v:,}（{v/COUNT:.3%}）' for v in vals)
        text.append(f"| {s}/{s+1} | {nums} | {effect(score['intervals']['long-history'+str(s)]['macro'])} |")
    text+=['','## 净增成功局数','',
           '| 对照 | 66/67 | 70/71 | 72/73 | 合计 | 平均变化及 95% 区间（百分点） |',
           '|---|---:|---:|---:|---:|---:|',*rows,'',
           '每项任务在每个测试库内按初态槽配对重抽 5,000 次，九个模型使用同一组抽样。区间只反映已训好模型的测试波动。'
           '这里只比较开发设置，不能替代[新种子和未用测试库的独立复核](LONG_MEMORY.md)。','',
           *secondary(score),'',
           '## 何时出现可见差异','',
           '训练初态表、材质和首个观测均已逐卡配对。第 1,950 步首次刷新时，旧记录为空。'
           '半衰期最早在第 3,550 步刷新时改变抽样。按同一时刻和并行环境匹配开局，统计这之前就可见的差异。'
           '终止差异只比较开局一致的回合，表中空白用短横线表示。','',
           '| 工作进程种子 | 最早不同开局 | 最早不同终止 | 首次刷新后分布总变差 |',
           '|---|---:|---:|---:|']
    for s,d in prefixes.items():
        for a in d['workers']:
            z=a['before_second']
            first,end=[z[k] if z[k] is not None else '—' for k in ('first_different_start','first_different_end')]
            text.append(f"| [{a['seed']}](decayPrefix{s}.json) | {first} | {end} | {a['tv'][1]:.6%} |")
    n=sum(a['different'] for d in prefixes.values() for a in d['workers'])
    text+=['',f'六个工作进程中有 {n} 个在半衰期产生作用前已观察到差异。'
           '这里核查抽样、开局及终止记录，无法据此断言每个模拟状态或策略更新都一致。','',
           '[九个模型及五库分项](decayScore53.json) · [初始登记](decayDesign53.json) · '
           '[配对计分](decay_score.py) · [前段核对](decay_prefix.py) · [本页生成脚本](decay_summary.py)']
    return '\n'.join(text)


if __name__=='__main__':
    print(render())
