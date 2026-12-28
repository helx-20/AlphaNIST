"""Distinct training slots and terminal weight concentration over the 84–88k leg."""
from pathlib import Path
from math import isclose
import sys
from dense_stage_note import read, TASKS, CODES
from dense_exposure import BANK, PARENT, HISTORY, ARMS

COUNT={'success_only':104964,'mixed':157107,'failure_only':73}
TERMS=['steps','completed','total','distinct','drawn_distinct','completed_distinct','historical',
       'historical_distinct','safety','restart','restart_unsafe','regular_short']


def check(x,limit):
    assert all(type(x[k]) is int and x[k]>=0 for k in TERMS)
    assert x['distinct']<=x['completed_distinct']<=x['drawn_distinct']<=limit
    assert x['historical_distinct']<=x['historical']<=x['total']<=x['completed']<=x['steps']
    assert x['historical_distinct']<=x['distinct']<=x['total']
    assert x['restart_unsafe']<=x['restart']<=x['total']
    assert len(x['safety_by_age'])==4 and sum(x['safety_by_age'])==x['safety']<=x['total']
    assert x['regular_short']<=x['safety_by_age'][0]
    assert x['regular_short']+x['restart_unsafe']<=x['safety']
    for key in ['raw','loss']:
        y=x[key]
        assert 0<=y['new_mass']<=y['mass']+1e-8
        assert y['squares']<=y['slotsquares']+1e-8
        for f,g,n in [('ess','squares','total'),('slot_ess','slotsquares','distinct')]:
            if x['total']:
                assert y[g]>0 and 1-1e-8<=y[f]<=x[n]+1e-8
                assert isclose(y[f],y['mass']**2/y[g],rel_tol=1e-10)
            else:
                assert y[f] is None and y[g]==y['mass']==0


def validate(z,back,u,receipts):
    assert z['kind']==('back' if back else 'base') and z['updates']==u and u in (36,4000)
    assert z['bank']==BANK and z['parent']==PARENT and z['history']=={str(k):v for k,v in HISTORY.items()}
    assert set(z['arms'])=={k for k in ARMS if k.startswith('back')==back}
    for tag,x in z['arms'].items():
        a=receipts[tag]
        assert a['model']['sha']==x['source']['actor'] and a['parent']==PARENT
        assert a['age']==84000+u and a['entropy_on']==u and a['entropy_off']==a['solver_faults']==0
        assert x['steps']==a['total']['steps']==u*8192*32 and x['total']==a['total']['failed']
        assert x['completed']==sum(b['completed'] for b in a['ranks'])
        assert x['safety']==sum(b['safety'] for b in a['ranks'])
        assert isclose(x['loss']['mass'],sum(b['normalized_failure_weight'] for b in a['ranks']),rel_tol=1e-8)
        assert back or x['restart']==0
        check(x,262144)
        assert len(x['tasks'])==len(TASKS) and x['history'].keys()==COUNT.keys()
        for name,h in x['history'].items():
            check(h,COUNT[name])
            assert h['historical']==(0 if name=='success_only' else h['total'])
            assert h['historical_distinct']==(0 if name=='success_only' else h['distinct'])
        for h in x['tasks']:
            check(h,262144)
        for group in (x['tasks'],list(x['history'].values())):
            for k in TERMS:
                assert x[k]==sum(h[k] for h in group)
            for j,v in enumerate(x['safety_by_age']):
                assert v==sum(h['safety_by_age'][j] for h in group)
            for key in ('raw','loss'):
                for m in ['mass','squares','slotsquares','new_mass']:
                    assert isclose(x[key][m],sum(h[key][m] for h in group),rel_tol=1e-9,abs_tol=1e-8)
        for key in ('raw','loss'):
            assert isclose(x[key]['new_mass'],x['history']['success_only'][key]['mass'],rel_tol=1e-10,abs_tol=1e-8)


def rows(root,all_six,u):
    out={}
    for kind in (['base','back'] if all_six else ['base']):
        z=read(root/f'exposure97{kind}{u}.json')
        r={t:read(root/f'{ARMS[t]}GrowplainS80U{u}.json',x['source']['sha']) for t,x in z['arms'].items()}
        validate(z,kind=='back',u,r)
        out.update(z['arms'])
    return {k:out[t] for k,t in zip(CODES,ARMS,strict=True) if t in out}


def frac(a,b):
    return f'{a/b:.2%}' if b else '—'


def render(data,u):
    p=data['P']
    d=data['D']
    print('# 训练数据的失败次数与初态覆盖\n')
    print(f'各组从 84,000 轮出发，开熵续训 {u:,} 轮，每组 {p["steps"]:,} 个仿真步。'
          'P 为原数据，M、D 按历史成败混合程度分别增加一倍、七倍份数。'
          +('后缀 R 表示有存档时随机从失败前八步或原初态开始。' if 'PR' in data else '各组从原初态开始。'))
    print('\n## 多见了多少种失败初态\n')
    print(f'D 相对 P 的失败总数变化 {d["total"]-p["total"]:+,}，出现过失败的初态数变化 {d["distinct"]-p["distinct"]:+,}。'
          '按原初态合并两张卡，同一初态在不同时间或不同恢复位置出错只数一次。\n')
    print('| 组 | 完成局数 | 失败数 | 训练失败率 | 安全失败 | 纯超时 | 有失败的初态 | 每个出错初态平均失败数 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k,x in data.items():
        n=x['total']
        print(f'| {k} | {x["completed"]:,} | {n:,} | {frac(n,x["completed"])} | {x["safety"]:,} | '
              f'{n-x["safety"]:,} | {x["distinct"]:,} | {n/x["distinct"]:.2f} |')
    print('\n## 终止权重集中在多少个初态上\n')
    print('使用训练记录中每次失败终止行归一化后的损失权重。按局以权重和的平方除以权重平方和，'
          '按初态先合并同一初态的全部终止权重再用同一公式。两列都只描述权重集中程度，'
          '未计成功局和整条轨迹的梯度，也未扣除不同初态间的相关性。\n')
    print('| 组 | 按局有效数 | 按初态有效数 | 每万步按局有效数 | 每万步按初态有效数 | 相对同组全程开局的按初态变化 |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,x in data.items():
        l=x['loss']
        delta=f'{l["slot_ess"]/data[k[0]]["loss"]["slot_ess"]-1:+.2%}' if len(k)>1 else '—'
        print(f'| {k} | {l["ess"]:,.0f} | {l["slot_ess"]:,.0f} | {10000*l["ess"]/x["steps"]:.3f} | '
              f'{10000*l["slot_ess"]/x["steps"]:.3f} | {delta} |')
    print('\n## 以前全成功的初态\n')
    print('76,000–84,000 轮共有 104,964 个训练初态从未失败。以下分母只含本次完成过至少一局的历史全成功初态。'
          '遇到的次数会影响再次观察到失败的机会，不能把比例变化直接当作策略退化或改善。\n')
    print('| 组 | 本次完成过的初态 | 其中失败过的初态 | 占比 | 失败次数 | 占全部失败权重 |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,x in data.items():
        v=x['history']['success_only']
        print(f'| {k} | {v["completed_distinct"]:,} | {v["distinct"]:,} | {frac(v["distinct"],v["completed_distinct"])} | '
              f'{v["total"]:,} | {frac(v["loss"]["mass"],x["loss"]["mass"])} |')
    print('\n## 分任务的失败初态数\n')
    print('| 组 | '+' | '.join(TASKS)+' |')
    print('|---|'+'---:|'*5)
    for k,x in data.items():
        print('| '+k+' | '+' | '.join(f"{v['distinct']:,}" for v in x['tasks'])+' |')
    print('\n以上均为训练分布内的描述量。不同训练库同时改变了开局难度和训练中实际见到的数据。'
          '最终成功率看统一五库测试。\n')
    sources=['base','back'] if 'PR' in data else ['base']
    print(' · '.join([f'[{n} 统计](exposure97{n}{u}.json)' for n in sources]+['[汇总代码](dense_exposure.py)']))


if __name__=='__main__':
    folder,stage,u=sys.argv[1:]
    assert stage in ('base','all')
    render(rows(Path(folder),stage=='all',int(u)),int(u))
