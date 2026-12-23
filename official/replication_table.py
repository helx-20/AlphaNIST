"""Render the fixed development choice and each replication stage, keeping their estimates separate."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from fixed_five import STAMP,TASKS,SEEDS,verify
from seed_selection import STARTS,entry,locked
from trials_index import LABEL


ROOT=Path(__file__).parent
MEASURES={'clean':'干净成功','safety':'安全失败','timeout':'纯超时','by100':'百步内成功'}
TASK_NAMES=['大齿轮','16 mm 方销','12 mm 方销','8 mm 圆销','RJ45']


def read(file):
    raw=file.read_bytes()
    return sha256(raw).hexdigest(),json.loads(raw)


def signed(x):
    return format(x,'+,d').replace('-','−')


def points(pair):
    return ('{:+.3f} [{:+.3f}, {:+.3f}]'.format(pair['pp'],*pair['interval'])).replace('-','−')


def development(folder):
    path=folder/'seedLock53.json'
    lock=sha256(path.read_bytes()).hexdigest()
    ledger=locked(path,lock)
    assert ledger['winner'] is not None
    for r in ledger['reports']:
        w=r['wave']
        stamp,report=read(folder/f'develop{w}.json')
        assert stamp==r['digest']
        control,rows=entry(report,w)
        assert control==ledger['controls'][report['machine']]
        assert rows==[q for q in ledger['ordered'] if q['wave']==w]
    _,sample=read(folder/'rankSensitivity53.json')
    assert sample['locked']==lock and sample['manifest']==STAMP and sample['method']==ledger['winner']
    assert sample['fixed_training'] and sample['diagnostic_only'] and sample['trials']==102400
    assert sample['tasks']==list(TASKS) and sample['banks']==list(SEEDS)
    ranked=sorted(ledger['ordered'],key=lambda v:(-v['net'],v['wave'],v['position']))
    order=sorted(sample['methods'],key=lambda x:x['rank'])
    assert sample['draws']==5000==sample['no_positive']+sum(r['first_in_draws'] for r in order)
    assert len(order)==len(ranked)==48
    for j,(r,q) in enumerate(zip(ranked,order,strict=True),1):
        assert (r['method'],r['net'],j)==(q['method'],q['net'],q['rank'])
        assert r['success']-ledger['controls'][r['machine']]['success']==q['net']
        assert abs(q['pp']-r['net']/1024)<1.e-10
        assert len(q['rank_without_bank'])==len(q['net_without_bank'])==5
        assert sum(q['net_without_bank'])==4*q['net']
    return lock,ledger,sample,ranked,order


def pairs(e,d,draws=5000):
    assert e['bootstrap']==draws and e['trials_per_arm']==204800
    assert e['seeds']==list(SEEDS) and e['tasks']==list(TASKS)
    assert d['trials_per_pair']==102400 and d['banks']==list(SEEDS) and d['tasks']==list(TASKS)
    base=d['delta']['clean']
    assert base['contrasts']==e['contrasts']
    assert e['by_task']==base['by_task'] and e['by_bank']==base['by_bank']
    assert len(e['pairs'])==2
    net=base['per_pair']
    assert e['net']==sum(net)
    for i,(p,label) in enumerate(zip(e['pairs'],('first','second'),strict=True),1):
        assert p['net']==net[i-1]==p['wins']-p['losses']==sum(p['by_task'])==sum(p['by_bank'])
        assert abs(e['contrasts'][label]['macro']['pp']-p['net']/1024)<1.e-10
    for m,row in d['delta'].items():
        assert row['net']==sum(row['by_task'])==sum(row['by_bank'])==sum(row['per_pair'])
        assert d['sign_order']==[-1,0,1]
        a=d['lane_signs'][m]
        assert sum(map(sum,a))==102400
        assert row['per_pair']==[sum(a[2])-sum(a[0]),sum(q[2]-q[0] for q in a)]
        assert abs(row['contrasts']['pooled']['macro']['pp']-row['net']/2048)<1.e-10
        for i in (1,2):
            assert row['per_pair'][i-1]==d['counts'][f'm{i}'][m]-d['counts'][f'c{i}'][m]
    assert set(d['delta'])==set(MEASURES)
    assert all(sum(d['delta'][m]['per_pair'][i] for m in ('clean','safety','timeout'))==0 for i in (0,1))
    for v,w in zip(e['leave_one_bank_out_pp'],e['by_bank'],strict=True):
        assert abs(v-(e['net']-w)*100/163840)<1.e-10
    lower=e['contrasts']['pooled']['macro']['interval'][0]
    assert e['passed'] is (min(net)>0 and lower>0.)


def stage(folder,k,lock,winner,prev):
    stamp,r=read(folder/f'seedReview{k}.json')
    _,d=read(folder/f'seedDetail{k}.json')
    assert r['previous']==prev and (prev is None)==(k==1)
    assert r['selection']==d['selection']==lock and r['winner']==d['winner']==winner
    assert r['manifest']==d['manifest']==STAMP and d['source']==stamp and r['phase']==d['phase']==k
    verify(r)
    e=r['effects']
    pairs(e,d)
    for i,seed in enumerate(STARTS[k-1],1):
        assert r['training'][f'c{i}']['ranks']==r['training'][f'm{i}']['ranks']
        for role,name in [('c','ordinary'),('m',winner)]:
            id_=f'{role}{i}'
            train=r['training'][id_]
            assert [q['seed'] for q in train['ranks']]==[seed,seed+1] and train['name']==name
            ctr=d['counts'][id_]
            totals=r['totals'][id_]
            assert d['training'][id_]['steps']==train['total']['steps']==262144000
            assert d['training'][id_]['raw_failure']==train['total']['failed']
            assert train['prefix_copies']==d['training'][id_]['copies']
            assert train['entropy']==train['solver_faults']==0
            assert train['model']['sha']==totals['sha']
            assert totals['success']==e['counts'][id_]['success']==ctr['clean']
            assert sum(totals['safety'])==ctr['safety'] and sum(totals['timeout'])==ctr['timeout']
            assert sum(ctr[t] for t in ('clean','safety','timeout'))==102400
    return stamp,e,d


def present(k,e,d):
    label='首次独立训练' if k==1 else '追加复现'
    status='通过' if e['passed'] else '未通过'
    out=[f'## {label}，{status}','',
         '| 训练种子 | 普通 PPO | 入选方法 | 配对赢局 | 配对输局 | 净增成功 | 成功率差及 95% 区间（百分点） |',
         '|---|---:|---:|---:|---:|---:|---:|']
    for i,key in enumerate(('first','second','pooled'),1):
        where=[i] if i<3 else [1,2]
        p=[e['pairs'][v-1] for v in where]
        count=[sum(d['counts'][f'{a}{v}']['clean'] for v in where) for a in 'cm']
        s=STARTS[k-1][i-1] if i<3 else None
        tag=f'{s}、{s+1}' if i<3 else '两对合计'
        frac=[f'{n/(102400*len(where)):.3%}' for n in count]
        wins,losses=[sum(row[q] for row in p) for q in ('wins','losses')]
        out.append('| '+' | '.join([tag,*frac,format(wins,','),format(losses,','),signed(wins-losses),
                                    points(e['contrasts'][key]['macro'])])+' |')
    out+=['','每对每臂 102,400 局。配对赢局指同一评测位置上入选方法成功、普通 PPO 失败。'
          '两对合计每臂 204,800 局，评测位置重复使用，区间以相同初态槽为单位对两对共同重抽。','',
          '| 变化 | 第一对 | 第二对 | 合计 | 平均差及 95% 区间（百分点） |',
          '|---|---:|---:|---:|---:|']
    for name,label in MEASURES.items():
        v=d['delta'][name]
        out.append('| '+' | '.join([label,*map(signed,v['per_pair']),signed(v['net']),
                                    points(v['contrasts']['pooled']['macro'])])+' |')
    out+=['','### 哪些任务和测试库有变化','',
          '下表为两对净增局数的合计，分母均为 40,960 局。每行按任务或测试库单独统计。','',
          '| 任务或库 | 成功 | 安全失败 | 纯超时 | 百步内成功 |','|---|---:|---:|---:|---:|']
    for axis,names in [('by_task',TASK_NAMES),('by_bank',[f'库 {s}' for s in SEEDS])]:
        for j,n in enumerate(names):
            values=[signed(d['delta'][m][axis][j]) for m in MEASURES]
            out.append('| '+' | '.join([n,*values])+' |')
    lo,hi=min(e['leave_one_bank_out_pp']),max(e['leave_one_bank_out_pp'])
    out+=['',f'每次去掉一张测试表，两对的平均增益范围为 {lo:+.3f} 至 {hi:+.3f} 个百分点。'
          '只用于检查单个库对结果的影响。','',
          '### 相同步数下实际收集的失败','',
          '| 训练种子 | 策略 | 失败局数 | 每万步失败次数 | 分裂产生的额外副本 |',
          '|---|---|---:|---:|---:|']
    for i,s in enumerate(STARTS[k-1],1):
        for code,name in [('c','普通 PPO'),('m','入选方法')]:
            v=d['training'][f'{code}{i}']
            assert abs(v['per10k']-v['raw_failure']/26214.4)<1.e-10
            out.append(f'| {s}、{s+1} | {name} | {v["raw_failure"]:,} | {v["per10k"]:.3f} | {v["copies"]:,} |')
    out+=['','每次训练用 262,144,000 个环境步。出现分裂时，一个开局能产生多条失败路径。'
          '收集的失败数与固定五库成功率分开计算。','',
          f'[训练和逐库汇总](seedReview{k}.json) · [配对转移和失败来源](seedDetail{k}.json)','']
    return out


def build(folder,n):
    assert n in (0,1,2)
    lock,l,sample,ranking,order=development(folder)
    w=l['winner']
    phases=[]
    prev=None
    for k in range(1,n+1):
        assert k==1 or phases[-1][0]['passed']
        prev,e,d=stage(folder,k,lock,w,prev)
        phases.append((e,d))
    headline=['已锁定，等待独立训练','首次独立训练通过，等待追加复现','两阶段均通过'][n]
    if n and not phases[-1][0]['passed']:
        headline=['','首次独立训练未通过','追加复现未通过'][n]
    out=['# 48 种配置筛选与独立训练复核','',f'**{LABEL[w]}（{w}）{headline}。**','',
         '所有策略从同一份 53,000 轮模型和优化器开始，使用原奖励和零熵系数，续训 1,000 轮。'
         '每次训练得到一个覆盖五项任务的共享策略。评测时使用固定五库、15 秒时限、随机动作和 0.9 限幅。','',
         '先按同机净增成功局数锁定唯一方法。后续每个阶段分别判断，每一对中入选方法的平均成功率都须高于配对普通组，'
         '且两对合并后差值的 95% 区间下限须严格大于零。首次独立训练通过才追加复现。'
         '区间只描述固定策略对槽抽样的敏感程度，不能反映训练种子波动。'
         '五库在筛选时已反复使用，换训练种子只能检验在这套库上能否复现。','']
    for k,(e,d) in enumerate(phases,1):
        out+=present(k,e,d)
    out+=['## 开发筛选','',
          '训练种子为 66、67。以下列出按同机净增成功局数排名的前五名。'
          '所有方法共用初态槽的配对重抽，统计每次有正增益且排第一的方法。重抽时训练结果固定。','',
          '| 开发排名 | 方法 | 净增成功 | 相对同机普通组（百分点） | 5,000 次重抽中居首次数 |',
          '|---:|---|---:|---:|---:|']
    for a,b in zip(ranking[:5],order[:5],strict=True):
        out.append(f'| {b["rank"]} | [{LABEL[a["method"]]}](develop{a["wave"]}.json) | '
                   f'{signed(a["net"])} | {b["pp"]:+.3f} | {b["first_in_draws"]:,} |')
    top=order[0]
    out+=['',f'分别去掉一张表时，已锁定方法在剩余四张表中的名次依次为 '
          +'、'.join(map(str,top['rank_without_bank']))+'。重抽居首频率不能解释为方法最优的概率。','',
          '[预先约定的规则与测试表顺序](ITERATION.md) · [锁定名单](seedLock53.json) · '
          '[开发结果](DEVELOPMENT_CN.md) · [排名敏感性](rankSensitivity53.json) · [制表](replication_table.py)']
    return '\n'.join(out)


if __name__=='__main__':
    assert len(sys.argv)==2
    print(build(ROOT,int(sys.argv[1])))
