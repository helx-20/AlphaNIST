"""Report time spent under opposite innovations separately from occupancy of the duplicate."""
from pathlib import Path
import json,sys
import numpy as np

from opposed_ledger import HISTORY,GATE,CAP,combine,digest,TASKS,audit,parents
from opposed_ledger import compare_pairing,aggregate
from renew_binary import total
from renew_gate import combine as sum_capacity

ARMS=('sprint','opposed')
NAME={'sprint':'独立分裂','opposed':'反向配对'}



def read(folder,name):
    return json.loads((folder/name).read_bytes())


def verify_part(d,report,k,first,n):
    assert k in ARMS and first in HISTORY and n in (36,4000)
    assert d['updates']==n and d['seed']==first and d['gate']==GATE
    assert d['tasks']==TASKS and d['margin']==350
    a=d[k]
    assert [r['seed'] for r in a['ranks']]==[first,first+1]
    check=aggregate(a['ranks'],n)
    for field,x in check.items():
        assert x==a[field]
    u=a['total']
    q=a['common']
    assert q['paired']<=min(q['copy'],q['source']) and q['count']<=q['paired']
    assert q['paired']==q['same_block']+q['past_block']
    assert q['past_pairs']<=q['crossed']<=q['past_block']<=u['cross_steps']
    assert q['copy']==u['steps'] and q['source']==u['original_steps']
    assert q['paired']+q['copy_alone']==q['copy'] and q['paired']+q['source_alone']==q['source']
    assert u['roots']+u['extra']==u['raw']
    b=a['mature']['all']
    assert b['split']<=q['count'] and b['opposite']+b['both']<=b['split']
    assert b['roots']<=u['acted'] and b['raw']<=u['raw']
    assert b['raw']>=2*b['both']+b['opposite']
    for field,y in total(a['mature']['tasks']).items():
        np.testing.assert_allclose(y,b[field],rtol=1.e-10,atol=1.e-7)
    if report is not None:
        audit(report,'sprint',first,n,CAP)
        assert report['stem']==f'Renew{k.capitalize()}S{first}U{n}'
        assert report['total']['failed']==u['raw'] and report['total']['safety']==u['safety']
        assert report['total']['unique_failed_starts']==u['roots']
        if n==4000:
            assert report['model']==a['time']['model'] and a['receipt']==a['time']['proof']
            assert a['time']['log']==report['log']
    if k=='opposed':
        assert d['proof']==report['pairing']
        for r,v in zip(a['ranks'],d['proof'],strict=True):
            assert v['seed']==r['seed'] and v['ticks']==32*n
            compare_pairing(combine(r['pairs']),v,combine(r['visits']))


def load(folder,last):
    assert last in HISTORY
    legs=[]
    prior={}
    for first in (74,76):
        for n in (36,4000):
            d=read(folder,f'opposedLedgerS{first}U{n}.json')
            for k in ARMS:
                if k=='sprint' and n==36:
                    verify_part(d,None,k,first,n)
                    continue
                name=f'Renew{k.capitalize()}S{first}U{n}.json'
                r=read(folder,name)
                assert d[k]['receipt']==digest(folder/name)
                verify_part(d,r,k,first,n)
                if first==76:
                    assert d[k]['previous']==prior[k][0]
                    parents(prior[k][1],r)
                if n==4000 and first==74:
                    prior[k]=(d[k]['receipt'],r)
            if n==4000:
                f=folder/f'sprintLedgerS{first}U4000.json'
                y=read(folder,f.name)
                assert d['history']==digest(f)==HISTORY[first]
                assert d['sprint']['receipt']==y['receipts']['sprint']
                assert d['sprint']['total']==y['traffic']['groups']['sprint']['total']
                assert d['sprint']['time']==y['time']['sprint']
                assert d['sprint']['mature']['all']==y['binary']['groups']['sprint']['all']
                legs.append(d)
        if first==last:
            break
    return legs


def table(legs,k):
    rows=[d[k] for d in legs]
    assert len(rows) in (1,2)
    t=combine([r['total'] for r in rows])
    q=combine([r['common'] for r in rows])
    m={f:sum(r['mature']['all'][f] for r in rows)
       for f in ('roots','raw','split','both','opposite')}
    tasks=[combine(list(z)) for z in zip(*(r['occupancy'] for r in rows),strict=True)]
    assert combine(tasks)==q
    c=sum_capacity([r['capacity'] for r in rows])
    times=[d['time']['training'] for d in rows]
    assert all(len(v)==2 and min(v)>0 for v in times)
    assert c['chosen']==q['count']==t['selected']
    assert c['nominal']==sum(c[f] for f in ('chosen','limited_by_age_or_history','limited_by_space','vetoes'))
    assert t['total_steps']==1048576000*len(rows)
    return dict(t=t,q=q,m=m,capacity=c,per_task=tasks,seconds=sum(max(v) for v in times),
                gpu_hours=sum(sum(v) for v in times)/3600)


def render(legs):
    s={k:table(legs,k) for k in ARMS}
    x,y=s.values()
    z=y['q']
    overhead=100*(y['seconds']/x['seconds']-1)
    end=72000+4000*len(legs)
    row=['# 反向配对在真实训练中覆盖了多少步','',
        f'从 72,000 轮到 {end:,} 轮，每组各用 {y["t"]["total_steps"]:,} 个仿真步。'
        f'反向配对实际产生 {z["count"]:,} 个副本，其中有 {z["paired"]:,} 个副本步与原道同时存活，'
        f'占副本步的 {100*z["paired"]/z["copy"]:.2f}%，占总步数的 {100*z["paired"]/y["t"]["total_steps"]:.2f}%。'
        f'与独立分裂相比，记录的训练用时变化为 {overhead:+.2f}%。','',
        '## 占用和实际配对','',
        '两路中任一路结束后，仍在运行的另一路恢复独立采样。下表把共同存活的最后一个动作也计入。'
        '一对在同一时刻只记一个共同步，并且只改变副本道的标准噪声。独立分裂列用同样办法统计两路共存时间，始终独立抽样。','',
        '| 项目 | 独立分裂 | 反向配对 | 反向减独立 |','|---|---:|---:|---:|']
    fields=[('名额上限','capacity','nominal'),('空道不足少用','capacity','limited_by_space'),
            ('候选不足少用','capacity','limited_by_age_or_history'),('净收益不足少用','capacity','vetoes'),
            ('分裂次数','q','count'),('副本总步数','q','copy'),('共同存活步数','q','paired'),
            ('其中跨越首次更新后的共同步','q','past_block'),('跨过至少一次更新的配对数','q','past_pairs'),
            ('原道先结束后副本单独运行的步数','q','copy_alone'),('副本先结束后原道单独运行的步数','q','source_alone'),
            ('训练结束时仍配对的数量，按段相加','q','active'),('实际行动的原开局','t','acted'),
            ('失败路径','t','raw'),('至少一路失败的原开局','t','roots'),('安全失败路径','t','safety')]
    for title,block,k in fields:
        a,b=x[block][k],y[block][k]
        row.append(f'| {title} | {a:,} | {b:,} | {b-a:+,} |')
    for title,k,den in [('训练用时，小时','seconds',3600),('进程耗时合计，卡时','gpu_hours',1)]:
        a,b=x[k]/den,y[k]/den
        row.append(f'| {title} | {a:.3f} | {b:.3f} | {b-a:+.3f} |')
    row+=['','每段取两卡中较慢进程的训练时长，再对各段求和。卡时按两进程各自时长求和。'
          '均不含短测、排队与评测。两次运行的硬件负荷和训练轨迹会变，时差不能单独归因于配对代码。','',
          '## 同时存活的时间按任务拆开','',
          '| 来源任务 | 独立分裂次数 | 反向配对次数 | 独立共同步 / 对 | 反向共同步 / 对 | 反向共同步 | 反向共同步占该任务副本步 |',
          '|---|---:|---:|---:|---:|---:|---:|']
    def frac(a,b,l=1.):
        return f'{l*a/b:.2f}' if b else '—'
    for title,a,b in zip(TASKS,x['per_task'],y['per_task'],strict=True):
        share=frac(b['paired'],b['copy'],100)
        row.append(f'| {title} | {a["count"]:,} | {b["count"]:,} | {frac(a["paired"],a["count"])} | '
                   f'{frac(b["paired"],b["count"])} | {b["paired"]:,} | {share+"%" if share!="—" else share} |')
    row+=['','## 给每次开局留满 350 步','',
          '这里只计每段结束前有足够时间观察完整结局的原开局。比例的分母为其中发生过分裂的开局数。','',
          '| 训练 | 完整开局 | 已分裂 | 两路都成功 | 一成一败 | 两路都失败 | 一成一败占比 |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for k in ARMS:
        m=s[k]['m']
        row.append(f'| {NAME[k]} | {m["roots"]:,} | {m["split"]:,} | {m["split"]-m["both"]-m["opposite"]:,} | '
                   f'{m["opposite"]:,} | {m["both"]:,} | {100*m["opposite"]/m["split"]:.3f}% |')
    row+=['','改变动作后，两组的后续状态、入选名单与开局次数都会变化。两路同为成功也可能贡献不同的策略梯度。'
          '上表只描述实际观测，不能据此计算独立重训的提速或推断梯度方差。','',
          '## 核验与记录','',
          '从原道与副本道下一次重置分别重建存活时长，与训练按步保存的配对数、退出方向和跨段次数核对。'
          '另用同一程序重算此前独立组的步数、失败开局和用时，逐项核回[原有记录](SPRINT_LEDGER_CN.md)。','']
    for d in legs:
        first=d['seed']
        tag=f'S{first}U4000'
        row.append(f'- [{first-2}–{first+2} 千轮明细](opposedLedger{tag}.json) · [训练记录](RenewOpposed{tag}.json) · '
                   f'[短测](RenewOpposedS{first}U36.json) · [短测核验](opposedLedgerS{first}U36.json)')
    row+=['','[事先方案](MIRROR_TRAIN_CN.md) · [复算程序](opposed_ledger.py) · [两路动作核验](opposed_check.py)']
    return '\n'.join(row)


if __name__=='__main__':
    print(render(load(Path(sys.argv[1]),int(sys.argv[2]))))
