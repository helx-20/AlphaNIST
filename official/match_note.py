"""Rebuild the shared-parent factorial table from the two independently sealed reports."""
from pathlib import Path
import sys

from grow_progress import here,digest,same,verify,TASK_NAMES,speed_table,signed
from match_suite import ORDER,EFFECTS,OUTCOMES,RISK,FLAT
from match_stream import RUNS

NAMES={'closed':'关熵时，风险减均匀','open':'开熵时，风险减均匀','interaction':'前两项之差',
       'cool_risk':'风险表上，关熵减开熵','cool_flat':'均匀表上，关熵减开熵'}


def check(root):
    data=here(root,'match65.json')
    stream=here(root,'matchStreams65.json')
    verify(data)
    assert tuple(data['order'])==ORDER and data['at']==59000 and data['machine']=='original'
    assert data['bootstrap']==5000 and data['joint']==list(EFFECTS)[:3]
    for f,keys in [('cool65reclose.json',RISK),('grow59.json',('growplain59',))]:
        assert data['checks'][f]==digest(root/f)
        same(data,here(root,f),keys)
    assert stream['through']==32000 and len(stream['by_seed'])==2
    for j,z in enumerate(stream['by_seed']):
        lengths=z['counts']
        assert z['seed']==68+j and set(lengths)==set(ORDER)
        assert z['common']['size']==min(lengths.values())>=4096 and 0<=z['same_slot']<=z['common']['size']
        for label,methods in [('risk',RISK),('flat',FLAT)]:
            assert z[label]['size']==min(lengths[m] for m in methods)
    for m,stem in RUNS.items():
        path=stem+'.json'
        training=here(root,path)
        assert stream['audits'][m]==digest(root/path)
        table=data['training'][m]
        assert training['stem']==stem and training['start']==data['setup']['start']
        assert training['initial_lr']==data['setup']['initial_lr']
        if m=='growplain59':
            assert training['updates']==7000 and training['reference']['table']==data['setup']['cells'][m]['table']
        else:
            assert training['updates']==1000 and training['model']['sha']==table['sha']
            assert stream['audits'][m]==table['audit'] and training['entropy']==data['setup']['cells'][m]['entropy']
        assert training['initial']==table['initial'] and training['first']==table['first']
        c=data['counts'][m]
        assert c['clean']==data['totals'][m]['success']
        assert c['safety']==sum(data['totals'][m]['safety']) and c['timeout']==sum(data['totals'][m]['timeout'])
        assert 0<=c['by100']<=c['by200']<=c['by350']<=c['clean']
    for key,weights in EFFECTS.items():
        a=data['comparisons'][key]
        assert a['clean']['net']==a['safety']['net']+a['timeout']['net']
        for k in OUTCOMES:
            v=a[k]
            sign=1 if k=='clean' else -1
            field='by_task' if k=='clean' else k
            want=[sign*sum(w*data['totals'][m][field][j] for m,w in zip(ORDER,weights,strict=True)) for j in range(5)]
            banks=[sign*sum(w*sum(row['models'][m][field]) for m,w in zip(ORDER,weights,strict=True)) for row in data['records']]
            assert v['by_task']==want and v['by_bank']==banks and sum(want)==v['net']==sum(banks)
            assert abs(v['net']/1024-v['pp'])<1.e-9 and v['interval'][0]<=v['interval'][1]
        if key!='interaction':
            assert a['clean']['wins']-a['clean']['losses']==a['clean']['net']
    return data,stream


def pp(x):
    return f'{x:+.3f}'.replace('-','−')


def ci(x):
    return '['+', '.join(map(pp,x))+']'


def render(data,stream):
    comp=data['comparisons']
    e=comp['closed']['clean']
    print('# 同一份 58,000 轮模型，收尾是否保留风险抽样？\n')
    print(f"**关熵时，保留风险表相对改回均匀抽样的差值为 {signed(e['net'])} 局"
          f"（{pp(e['pp'])} 个百分点，逐项配对 95% 区间 {ci(e['interval'])}）。** "
          f"均匀组失败、风险组成功 {e['wins']:,} 局，反过来 {e['losses']:,} 局。\n")
    print('四组都从同一份已更新两次 criticality、没有分裂的策略出发，保留网络、归一化参数和优化器，'
          '重启仿真并训练 1,000 轮。风险组保留第二次更新的抽样表，均匀组在全库等概率抽取。'
          '四组的目标均为五任务等权，按开局的目标概率与实际抽取概率之比修正训练权重。'
          '每个模型全程用自身策略，在固定五库上各跑 102,400 局。\n')
    speed_table([('关熵' if i%2==0 else '开熵 0.006','风险表' if m in RISK else '全库均匀',data['counts'][m])
                 for i,m in enumerate(ORDER)])
    print('\n## 抽样和关熵各改变了什么\n')
    print('正数表示多成功或少失败。安全失败减少与纯超时减少相加等于净增成功。'
          '前两项之差为关熵时的抽样收益减去开熵时的抽样收益。正值表示前者更高，两项也可能都为负。\n')
    print('| 比较 | 净增成功 | 安全失败减少 | 纯超时减少 | 成功率差，百分点 | 逐项 95% 区间 | 前三项同时 95% 区间 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,label in NAMES.items():
        row=comp[k]
        c=row['clean']
        joint=ci(c['joint']) if k in data['joint'] else '—'
        print('| '+label+' | '+' | '.join(signed(row[t]['net']) for t in OUTCOMES)
              +f" | {pp(c['pp'])} | {ci(c['interval'])} | {joint} |")
    print('\n### 净增成功按任务分开看\n')
    print('| 比较 | '+' | '.join(TASK_NAMES)+' | 合计 |')
    print('|---|'+'---:|'*6)
    for k,label in NAMES.items():
        r=comp[k]['clean']
        print('| '+label+' | '+' | '.join(signed(v) for v in (*r['by_task'],r['net']))+' |')
    print('\n固定表、任务和初态槽，四列共用 5,000 次重抽。逐项区间取 2.5% 和 97.5% 分位数。'
          '同时区间按前三个成功率差相对原差值的最大绝对偏差，取第 95 百分位作为半宽。'
          '每项仅训练一次，区间不覆盖训练波动，尤其不能从交互项跨零断定没有交互。\n')
    print('## 对齐核验与解释范围\n')
    print('四条训练都在第 59,000 轮取值，收尾期间各自保持同一张抽样表。'
          '按两卡的开局次序分别复算，前 32,000 步四组共有的抽签随机数逐项相同。'
          '同表两组的首批观测、初态槽及权重均对齐，按共同开局数检查的槽序也一致。\n')
    print('| 训练种子 | 四组共同抽签数 | 风险两组核对槽数 | 均匀两组核对槽数 | 跨表抽到相同槽 |')
    print('|---|---:|---:|---:|---:|')
    for r in stream['by_seed']:
        print(f"| {r['seed']} | {r['common']['size']:,} | {r['risk']['size']:,} | {r['flat']['size']:,} | {r['same_slot']:,} |")
    print('\n首轮的 32 批动作中，下表按同一张表、同一张卡比较开熵与关熵的记录，列出一致批数。'
          '相同随机状态不保证不同仿真产生相同观测或动作。\n')
    print('| 开局 | 种子 | 采样前随机状态 | 采样后随机状态 | 实际动作 | 首次更新前随机状态一致 |')
    print('|---|---:|---:|---:|---:|---|')
    for label,(a,b) in [('风险',RISK),('均匀',FLAT)]:
        for v in data['setup']['first'][a+'_vs_'+b]['actions']:
            print(f"| {label} | {v['seed']} | "+' | '.join(str(32-len(v[k])) for k in ('before','after','actions'))
                  +' | '+('是' if v['update'] else '否')+' |')
    print('\n这个对照仅衡量从该起点再训一千轮时保留风险表的效果。没有比较更新前后两版风险表，'
          '无法分离第二次更新本身或前四千轮的贡献。它也不参与 59,000 轮的原筛选或换种子复核。\n')
    print('[预定方案](MATCH_CN.md) · [五库摘要](match65.json) · [抽签核对](matchStreams65.json) · '
          '[逐局分析](match_suite.py) · [训练原件核对](match_stream.py)')


if __name__=='__main__':
    render(*check(Path(sys.argv[1])))
