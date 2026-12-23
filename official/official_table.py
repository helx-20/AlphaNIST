"""Print verified paired tables for the official 59k continuation."""
import json
from pathlib import Path
from fixed_five import STAMP,TASKS,SEEDS,verify
from state_risk import digest


LABELS={'base53':'共同起点 53,000','adaptive54':'官方 54,000','adaptive59':'官方 59,000',
        'plain54':'普通 54,000','plain59':'普通 59,000',
        'fixed59':'固定分类器分裂 59,000','fresh59':'更新分类器分裂 59,000'}
NAMES=['大齿轮','16 mm 方销','12 mm 方销','8 mm 圆销','RJ45']
FIELDS=['clean','safety','timeout','by100']


def rate(n):
    return f'{n / 1024:.3f}%'


def signed(x):
    return f'{x:+,d}'.replace('-','−')


def interval(q):
    est=q['pp']
    a,b=q['interval']
    assert a<=est<=b
    return f'{est:+.3f} [{a:+.3f}, {b:+.3f}]'.replace('-','−')


def validate(root):
    load=lambda name:json.loads((root/name).read_bytes())
    d=load('officialEndpoint58.json')
    for field,name in [('endpoint','adaptiveFive59000.json'),('origin','endpointOrigin54.json')]:
        assert digest(root/name)==d[field]
    assert d['manifest']==STAMP and d['trials']==102400
    assert list(TASKS)==d['tasks'] and list(SEEDS)==d['banks']
    long=load('adaptiveFive59000.json')
    short=load('officialFive.json')
    assert verify(long)==verify(short)
    path=root/'AdaptiveS68U5000.json'
    assert digest(path)==long['adaptive_audit']
    log=load(path.name)
    assert log['trace'][-1]['sha']==long['totals']['adaptive59']['sha']
    assert log['parent']==short['totals']['official']['sha']
    assert log['total']['steps']==1310720000 and len(log['windows'])==50 and log['solver_faults']==0
    counts=d['counts']
    for label,part in {**long['totals'],'adaptive54':short['totals']['official'],
                       'plain54':short['totals']['ordinary']}.items():
        q=counts[label]
        assert part['success']==q['clean']
        for name in ('safety','timeout'):
            assert sum(part[name])==q[name]
    check(d)
    return d


def check(d):
    counts=d['counts']
    assert counts.keys()==LABELS.keys()
    for row in counts.values():
        assert row['clean']+row['safety']+row['timeout']==102400
        assert 0<=row['by100']<=row['clean']
    assert set(d['official_minus'])==set(LABELS)-{'adaptive59'}
    pairs=[*d['official_minus'].values(),d['official_minus_ordinary54'],d['ordinary_change']]
    assert all(pair['candidate']=='adaptive59' and pair['reference']==name
               for name,pair in d['official_minus'].items())
    assert [p['candidate'] for p in pairs[-2:]]==['adaptive54','plain59']
    assert all(p['reference']=='plain54' for p in pairs[-2:])
    for r in pairs:
        a=counts[r['candidate']]
        b=counts[r['reference']]
        assert r['slots']['total']==37530
        for key in FIELDS:
            v=r['outcomes'][key]
            assert v['net']==a[key]-b[key]==sum(v['by_task'])==sum(v['by_bank'])==v['won']-v['lost']
            assert abs(v['net']/1024-v['macro']['pp'])<1.e-10
    for key in FIELDS:
        diff=d['change_in_gap'][key]
        assert diff['net']==d['official_minus']['plain59']['outcomes'][key]['net']-pairs[-2]['outcomes'][key]['net']
        assert abs(diff['net']/1024-diff['macro']['pp'])<1.e-10


def table(d):
    counts=d['counts']
    rows=['## 官方续训到 59,000 轮的五库结果','',
          '每个模型在同一套五库各跑 102,400 局。百步内成功是干净成功的子集。'
          '普通组指任务等权、任务内均匀抽样、关闭熵奖励的 PPO。两种分裂方法都从同一个 54,000 轮分裂模型出发。','',
          '| 模型 | 干净成功 | 五项平均 | 安全失败 | 纯超时 | 百步内成功 |',
          '|---|---:|---:|---:|---:|---:|']
    for key,label in LABELS.items():
        q=counts[key]
        line=[label,format(q['clean'],','),rate(q['clean']),*[format(q[k],',') for k in FIELDS[1:]]]
        rows.append('| '+' | '.join(line)+' |')
    rows+=['','### 官方 59,000 轮减去各参照','',
           '下表除成功率一栏外都按局数计。安全失败与纯超时的负值表示减少。','',
           '| 参照 | 净增成功 | 成功率差及 95% 区间（百分点） | 安全失败变化 | 纯超时变化 | 百步内成功变化 |',
           '|---|---:|---:|---:|---:|---:|']
    for ref in LABELS:
        if ref=='adaptive59':
            continue
        z=d['official_minus'][ref]['outcomes']
        line=[LABELS[ref],signed(z['clean']['net']),interval(z['clean']['macro']),
              *[signed(z[k]['net']) for k in FIELDS[1:]]]
        rows.append('| '+' | '.join(line)+' |')
    before=d['official_minus_ordinary54']['outcomes']['clean']['net']
    after=d['official_minus']['plain59']['outcomes']['clean']['net']
    delta=d['change_in_gap']['clean']
    rows+=['',f'同轮官方减普通的成功局数差从 {signed(before)} 变为 {signed(after)}，'
           f'两组相差的绝对局数从 {abs(before):,} 变为 {abs(after):,}。'
           f'有符号差值的变化为 {signed(delta["net"])} 局，换算为 {interval(delta["macro"])} 个百分点。'
           '区间按相同的初态槽对四个模型一起重抽。','',
           '### 官方续训前后及同轮比较','',
           '| 任务 | 59,000 对官方 54,000 净增成功 | 安全失败变化 | 纯超时变化 | 59,000 对普通同轮净增成功 | 同轮成功率差及 95% 区间（百分点） |',
           '|---|---:|---:|---:|---:|---:|']
    a,b=[d['official_minus'][k]['outcomes'] for k in ('adaptive54','plain59')]
    for i,k in enumerate(TASKS):
        z=b['clean']
        assert abs(z['by_task'][i]/204.8-z[k]['pp'])<1.e-10
        line=[NAMES[i],*[signed(a[v]['by_task'][i]) for v in FIELDS[:3]],
              signed(z['by_task'][i]),interval(z[k])]
        rows.append('| '+' | '.join(line)+' |')
    rows+=['','一次训练只产生一个共享策略。各轮复用相同五库，按库和任务分层，在层内配对重抽初态槽 5,000 次。'
           '区间只涵盖固定策略在这些槽上的评测波动。官方组与普通组同时存在采样方式、训练初态表、开局进度和熵系数差异，无法单独识别熵的作用。','',
           '[训练摘要](AdaptiveS68U5000.json) · [59,000 轮四组核对](adaptiveFive59000.json) · '
           '[逐任务、分库及转移计数](officialEndpoint58.json) · [生成表格](official_table.py)']
    return '\n'.join(rows)


if __name__=='__main__':
    print(table(validate(Path(__file__).parent)))
