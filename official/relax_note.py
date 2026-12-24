"""Link both C/D restarts to the registered parents, training tape audits and the original C scores."""
from pathlib import Path
import sys
import numpy as np

from finish_lock import spec as original
from finish_note import PARENTS,check as earlier,signed
from grow_progress import here,digest,verify,TASK_NAMES
from match_note import ci,pp
from relax_evidence import check as evidence
from relax_lock import SEEDS,TRIALS,ORIGINS,STEPS,reference,spec
from relax_suite import ORDER,OUTCOMES,check_pair

NAMES=('分裂权重占全步权重','分裂权重占失败终止步权重','分裂权重占失败前序与终止步分摊权重')


def validate(data):
    assert tuple(data['order'])==ORDER and data['at']==65000 and data['machine']=='original'
    assert data['bootstrap']==5000 and set(data['contrasts'])==set(PARENTS)
    rows=verify(data)
    d=data['contrasts']
    for i,name in enumerate(PARENTS):
        item=d[name]
        for j,key in enumerate(OUTCOMES):
            v=item[key]
            assert v['net']==sum(v['by_task'])==sum(v['by_bank'])
            assert abs(v['net']/1024-v['pp'])<=1.e-10
            assert abs(sum(v['by_task'][1:])/819.2-v['other_four_pp'])<=1.e-10
            assert np.shape(v['task_intervals'])==(2,5)
            for lo,hi in [v['interval'],v['other_four_interval'],*zip(*v['task_intervals'],strict=True)]:
                assert -100.000001<=lo<=hi<=100.000001
            if i==2:
                for field in ('by_task','by_bank'):
                    assert v[field]==[sum(t)/2 for t in zip(*(d[o][key][field] for o in ORIGINS),strict=True)]
                continue
            c,z=ORDER[i*2:i*2+2]
            metric='by_task' if not j else key
            sign=1 if not j else -1
            assert v['by_task']==[sign*(x-y) for x,y in zip(data['totals'][z][metric],data['totals'][c][metric],strict=True)]
            assert v['by_bank']==[sign*(sum(b['models'][z][metric])-sum(b['models'][c][metric])) for b in data['records']]
            assert v['net']==sign*(data['counts'][z][key]-data['counts'][c][key])
            if not j:
                assert v['wins']-v['losses']==v['net']
                assert 0<=v['wins']<=102400-data['counts'][c]['clean']
                assert 0<=v['losses']<=102400-data['counts'][z]['clean']
        for field in ('by_task','by_bank'):
            assert item['clean'][field]==[a+b for a,b in zip(item['safety'][field],item['timeout'][field],strict=True)]
    return rows


def weights(a):
    assert a.shape==(4,3,5,4) and (a>=0).all() and np.isfinite(a).all()
    assert np.all(a[1]<=a[2]) and np.all(a[2]<=a[3])
    assert a[0,0].sum()==262144*STEPS
    np.testing.assert_allclose(a[0].sum((1,2)),262144*STEPS,rtol=1.e-7)
    return 100*a[:3,1:,:,:2].sum((2,3))/a[:3,1:].sum((2,3))


def check(root):
    data=here(root,'relax65.json')
    rows=validate(data)
    previous=earlier(root)[0]
    assert verify(previous)==rows and data['prior']==digest(root/'finish65.json')
    ref=here(root,'relaxReference65.json')
    anchor=digest(root/'finishParents65.json')
    assert ref['anchors']==anchor
    table={}
    for i,key in enumerate(TRIALS):
        c,d=ORDER[2*i:2*i+2]
        assert (c,d)==(reference(key)+'65',key+'65')
        left,right=[data['training'][k] for k in (c,d)]
        check_pair(left,right)
        for field in ('training','counts','totals'):
            assert data[field][c]==previous[field][c]
        for a,b in zip(data['records'],previous['records'],strict=True):
            for fld in ('models','logs'):
                assert a[fld][c]==b[fld][c]
        for n in (40,STEPS):
            seq=here(root,f'relaxStreams65{key}u{n}.json')
            assert seq['order']==[reference(key),key] and seq['source']==ORIGINS[i]
            assert seq['anchors']==anchor and seq['updates']==n
            for (m,t),builder in zip(((c,left),(d,right)),(original,spec),strict=True):
                file=builder(m[:-2],n)[0]+'.json'
                item=here(root,file)
                sha=digest(root/file)
                assert sha==seq['audits'][m[:-2]]==t['pilot' if n==40 else 'audit']
                assert item['method']==m[:-2] and item['solver_faults']==0 and item['seeds']==list(SEEDS)
                assert item['updates']==n and item['entropy']==0. and item['total']['steps']==262144*n
                for fld in ('source','arm','anchors','code','start','classifier','risk','table','ratio','initial','first'):
                    assert item[fld]==t[fld]
                if n==STEPS:
                    assert t['sha']==item['model']['sha']==data['totals'][m]['sha']
                    assert item['prefix']==t['log'] and item['pilot']==t['pilot']
                if m==d:
                    evidence(item)
            for s,row in zip(SEEDS,seq['ranks'],strict=True):
                assert row['seed']==s and row['common']==min(row['lengths'])>=4096
                for k in ('before','after','actions'):
                    z=row['actions'][k]
                    assert len(z['before_split'])==8 and z['before_split'][0]
                    assert z['first_eight']==sum(z['before_split'])
        base=ref['results'][reference(key)]
        assert base['audit']==left['audit'] and [r['seed'] for r in base['ranks']]==list(SEEDS)
        x=np.sum([r['stats'] for r in base['ranks']],0)
        y=np.sum([r['optimizer']['stats'] for r in item['ranks']],0)
        standard=here(root,original(reference(key),STEPS)[0]+'.json')
        for a,b in zip(base['ranks'],standard['ranks'],strict=True):
            np.testing.assert_allclose(np.array(a['stats'])[1,1].sum(),b['normalized_failure_weight'],rtol=2.e-7)
        assert x[1,0].sum()==standard['total']['failed'] and y[1,0].sum()==item['total']['failed']
        table[ORIGINS[i]]=(weights(x),weights(y),seq,standard,item)
    return data,table


def verdict(d):
    a,b=[d[k]['clean']['net'] for k in ORIGINS]
    lo,hi=d['mean']['clean']['interval']
    if a*b<=0:
        return '两起点没有同向变化，尚未分清放宽权重的影响。'
    if lo<=0<=hi:
        return '两起点方向一致，但均值区间跨零，尚未分清放宽权重的影响。'
    verb='提高' if a>0 else '降低'
    return f'两起点都{verb}，在这组固定策略的配对评测中，均值区间未跨零。仍需独立训练验证。'


def render(data,table):
    d=data['contrasts']
    m=d['mean']['clean']
    lines=['# 放宽分支权重对最后 1,000 轮的影响','',
           f'两起点等权，放宽版 D 相对原校正版 C 的五任务成功率变化为 **{pp(m["pp"])} 个百分点**，'
           f'配对 95% 区间为 {ci(m["interval"])}。'+verdict(d),'',
           '两组都从各自的第 64,000 轮重新启动，使用相同的第五次更新风险表、全局分裂规则和训练种子 152、153。'
           '关熵训练 1,000 轮。D 仅把损失中的 1/4、1/2 分支系数放宽至 1/2、约 0.707。'
           '成功与失败分支都会加重。D 有意偏向高风险路径，不能完整校正回原分布。'
           '这项探索不改变[原三组对照](FINISH_EVAL_CN.md)或正式复核。详见[事先方案](RELAX_CN.md)。','',
           '## 同起点比较','',
           '| 64,000 轮前 | C 成功率 | D 成功率 | D 赢 / 输 | 净增成功 | 少安全失败 | 少超时 | 成功率差与区间（百分点） |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for i,k in enumerate(PARENTS):
        z=d[k]
        x=z['clean']
        rates=['—','—']
        flips='—'
        if i<2:
            rates=[f"{data['totals'][a]['macro']*100:.3f}%" for a in ORDER[2*i:2*i+2]]
            flips=f"{x['wins']:,} / {x['losses']:,}"
        lines.append(f"| {PARENTS[k]} | {rates[0]} | {rates[1]} | {flips} | {signed(x['net'])} | "
                     f"{signed(z['safety']['net'])} | {signed(z['timeout']['net'])} | {pp(x['pp'])} {ci(x['interval'])} |")
    lines+=['','每模型用固定五库 102,400 局，五任务等权。赢指同一评测道上 C 失败、D 成功，输反之。'
            '安全失败与纯超时的减少量相加等于净增成功数。两起点均值的局数按每 102,400 局折算。','',
            '## 大齿轮和 RJ45 是否受益','',
            '原轨迹回放中这两项的失败前序分摊权重增幅最大。下表列出重训后每项的净增成功数及两起点的平均差。','',
            '| 任务 | 此前不分裂 | 此前有分裂 | 等权均值 | 平均成功率差与区间（百分点） | 少安全失败 | 少超时 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for j,label in enumerate(TASK_NAMES):
        a,b=[d[k]['clean']['by_task'][j] for k in ORIGINS]
        s,t=[d['mean'][k]['by_task'][j] for k in OUTCOMES[1:]]
        band=[v[j] for v in m['task_intervals']]
        lines.append(f"| {label} | {signed(a)} | {signed(b)} | {signed(s+t)} | {pp((s+t)/204.8)} {ci(band)} | {signed(s)} | {signed(t)} |")
    lines+=['','去掉大齿轮后，其余四项的等权平均成功率变化如下。','']
    for k,label in PARENTS.items():
        z=d[k]['clean']
        lines.append(f"- {label}为 {pp(z['other_four_pp'])} 个百分点，区间 {ci(z['other_four_interval'])}。")
    lines+=['','## 实际进入 PPO 的分支权重','',
            '每个数值是已分裂路径占对应类别总权重的百分比。每卡每次更新独立归一。每两列在同一批轨迹上重算，'
            '可隔离公式对权重的直接作用。横跨 C 和 D 的比较还包含随训练改变的策略和轨迹。','',
            '| 64,000 轮前 | 比例 | C 实际 | C 轨迹放宽 | D 轨迹原校正 | D 实际 |',
            '|---|---|---:|---:|---:|---:|']
    for k in ORIGINS:
        x,y=table[k][:2]
        for j,label in enumerate(NAMES):
            values=' | '.join(f'{v:.2f}%' for v in (*x[j],*y[j]))
            lines.append(f'| {PARENTS[k]} | {label} | {values} |')
    lines+=['','失败前序按同一批 32 步内后代的失败份额分摊。这只描述系数分配，不能直接解释为梯度贡献。'
            '固定 D 轨迹反算原校正的统计保存在训练摘要中。','',
            '| 64,000 轮前 | 组别 | 分支副本数 | 失败条数 | 有过失败的开局数 |',
            '|---|---|---:|---:|---:|']
    for k in ORIGINS:
        for label,item in zip(('C','D'),table[k][-2:],strict=True):
            copies=sum(v['branches']['copies'] for v in item['ranks'])
            a=item['total']
            lines.append(f"| {PARENTS[k]} | {label} | {copies:,} | {a['failed']:,} | {a['unique_failed_starts']:,} |")
    lines+=['','## 核对范围','']
    for k in ORIGINS:
        rows=table[k][2]['ranks']
        n='、'.join(f"{z['common']:,}" for z in rows)
        actions='、'.join(str(z['actions']['actions']['first_eight']) for z in rows)
        lines.append(f"- {PARENTS[k]}的两张卡分别有 {n} 个共同开局随机数及相同槽号。首次分裂前的 8 步里，"
                     f'两卡分别有 {actions} 步的整批动作逐值一致。')
    lines+=['','每个起点仅训练一次，两起点共用种子。五库反复使用。各表各任务内按 37,530 个不同初态槽聚类，'
            '全部模型共用 5,000 次配对重抽。95% 区间逐项给出，只反映固定模型的测试波动，'
            '未校正多项比较，也不覆盖重新训练的波动。','',
            '[配对结果](relax65.json) · [C 逐步重建](relaxReference65.json) · [上一次固定轨迹回放](GROW_LOSS_CN.md)']
    return '\n'.join(lines)


if __name__=='__main__':
    print(render(*check(Path(sys.argv[1]))))
