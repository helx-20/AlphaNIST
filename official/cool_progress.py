"""Check the two 1k immediate-cooldown controls against trained and measured endpoints."""
from pathlib import Path
import sys

from grow_progress import here,digest,anchor,paired,same,speed_table,contrast,tasks,signed,effect
from five_banks import OFFICIAL

SPECS={
    'direct':('direct55',('poolplain59','poolplain55','flowplain59'),'SearchPoolplainS66U',54),
    'reclose':('reclose59',('growplain59','flowplain59','flowplain58'),'SearchGrowplainS68U',58),
}


def check(root,kind):
    n,refs,stem,k=SPECS[kind]
    d=here(root,f'cool65{kind}.json')
    paired(d)
    assert d['kind']==kind and d['at']==1000*(k+1)
    # cool_suite.run registers the original models before the new extension.
    order=refs if kind=='direct' else (*refs[1:],refs[0])
    assert d['candidate']==n and tuple(d['order'])==(*order,n) and d['reference']==refs[0]
    assert tuple(d['pairs'])==refs
    for m,v in d['pairs'].items():
        assert v['candidate']==n and v['reference']==m
    t=d['training'][n]
    assert t['stem']==stem+'1000'
    for length,proof in ((40,t['pilot']),(1000,t['audit'])):
        file=f'{stem}{length}.json'
        assert digest(root/file)==proof
        a=here(root,file)
        for key in ('start','initial','first','table','kind'):
            assert a[key]==(kind if key=='kind' else t[key])
        assert a['entropy']==0 and a['updates']==length and a['age']==k*1000+length
        assert a['total']['steps']==262144*length and a['seeds']==([66,67] if k==54 else [68,69])
    assert a['model']['sha']==t['sha'] and a['prefix']==t['log']
    if kind=='direct':
        anchor(root,d,55,['poolplain55'])
        anchor(root,d,59,['poolplain59','flowplain59'])
        assert t['start']==OFFICIAL==d['training']['poolplain55']['parent']
        assert d['training']['poolplain55']['entropy_on']==1000
        assert d['training']['poolplain59']['entropy_off']==1000
    else:
        anchor(root,d,58,['flowplain58'])
        anchor(root,d,59,['flowplain59'])
        e=here(root,'grow59.json')
        same(d,e,['flowplain58','flowplain59','growplain59'])
        first=d['checks']['first_rollout']
        assert len(first)==2
        for j,v in enumerate(first):
            assert v['seed']==68+j and type(v['update'])==bool
            for key in ('before','after','actions'):
                assert sorted(set(v[key]))==v[key] and all(0<=x<32 for x in v[key])
        grown=d['training']['growplain59']
        assert grown['parent']==t['start']==d['training']['flowplain58']['sha']
        assert grown['initial']==t['initial'] and grown['first']==t['first']
        assert grown['entropy_on']==1000 and grown['entropy_off']==0
    return d


def alignment(root,d):
    """Check equal-step and displaced alignment independently against the startup prefixes."""
    proof=here(root,'firstAll65.json')
    initial=here(root,'firstOpen65.json')
    logs=proof['inputs']
    assert set(logs)=={'60','7000','40','1000'} and proof['steps']==32
    assert all(logs[k]==r for k,r in initial['inputs'].items())
    assert initial['pairs']['60_7000']==proof['pairs']['60_7000']
    for n in ('40','60','1000'):
        actual=here(root,'SearchGrowplainS68U'+n+'.json')
        for key in ('initial','first','actions'):
            assert logs[n][key]==actual[key]
    for n,model in [('1000','reclose59'),('7000','growplain59')]:
        for key in ('initial','first'):
            assert logs[n][key]==d['training'][model][key]
    result=[]
    for i,row in enumerate(d['checks']['first_rollout']):
        r=proof['pairs']['7000_1000'][i]
        assert row['seed']==r['seed']==68+i
        a,b=[logs[k]['actions'][i] for k in ('7000','1000')]
        assert r['update_equal']==row['update']==(a['update']==b['update'])
        assert r['last']==[v['after'][-1]==v['update'] for v in (a,b)]
        assert r['adjacent']==[sum(u==w for u,w in zip(v['after'][:-1],v['before'][1:],strict=True)) for v in (a,b)]
        for key in ('before','after','actions'):
            assert row[key]==[j for j in range(32) if a[key][j]!=b[key][j]]
            assert r[key]==[j for j in range(32) if j not in row[key]]
        z=[[j,k] for j in range(32) for k in range(32)
           if all(a[v][j]==b[v][k] for v in ('before','after'))]
        assert z==r['pairs']
        offsets=[j-k for j,k in z]
        assert r['offsets']==[[t,offsets.count(t)] for t in sorted(set(offsets))]
        result.append(r)
    return result


def explain_alignment(root,d):
    print('\n### 把调用顺序和随机数状态分开核对\n')
    print('下表按开熵版的步号减关熵版的步号分组，只计采样前后状态均相同的调用。'
          '例如步差 +2 表示开熵版第 2 步与关熵版第 0 步这类配对。两边都从第 0 步计数，'
          '不移动或替换实际训练数据。连续次数指一次采样后的随机状态与紧接着一次采样前相同。\n')
    print('| 进程种子 | 开熵版连续次数 | 关熵版连续次数 | 步差和匹配次数 |')
    print('|---|---:|---:|---|')
    for r in alignment(root,d):
        a,b=r['adjacent']
        msg='、'.join(f'{signed(v)}（{n} 次）' for v,n in r['offsets']) or '无匹配'
        print(f"| {r['seed']} | {a}/31 | {b}/31 | {msg} |")
    print('\n共享开局和进程种子不能保证动作随机状态或仿真轨迹一致。熵系数要到首次 PPO 更新时才通过梯度影响策略。[两版首轮摘要](firstAll65.json) · [核对方法](first_alignment.py)')


def render(root):
    a,b=[check(root,k) for k in SPECS]
    same(a,b,['flowplain59'])
    print('# 什么时候关熵？两条 1,000 轮对照\n')
    u=a['pairs']['poolplain59']['outcomes']['clean']
    v=b['pairs']['growplain59']['outcomes']['clean']
    print(f"从官方 54,000 轮直接关熵训练 1,000 轮，成功率 **{a['counts']['direct55']['clean']/1024:.3f}%**，"
          f"相对先开熵 4,000 轮再关熵 1,000 轮的固定风险组相差 {signed(u['net'])} 局。"
          f"从更新两次风险模型的 58,000 轮重启，同样训练 1,000 轮，关熵减开熵为 **{signed(v['net'])} 局**，"
          f"差值及配对 95% 区间为 {effect(v)} 个百分点。\n")
    print('所有策略只在训练中按风险重采初态，不分裂。每个模型的评测都用同一套 102,400 局，五任务等权，'
          '随机动作、0.9 倍限幅、15 秒。下表中每行均为直接关熵组减对应参照组。'
          '败转胜和胜转败按相同初态和随机序号配对。失败数减少为负。区间单位为百分点。\n')
    cases=[
        ('54,000 轮开始，初版风险表',a,[
            '固定风险 59,000，先开后关','固定风险 55,000，持续开熵','更新风险 59,000，先开后关']),
        ('58,000 轮开始，第二次更新后的风险表',b,[
            '延长 59,000，重启开熵','原 59,000，连续关熵','58,000，重启前'])]
    for i,(heading,d,reftext) in enumerate(cases):
        method=d['candidate']
        print('## '+heading+'\n')
        title='直接关熵至 55,000' if i==0 else '重启关熵至 59,000'
        names=dict(zip(SPECS[d['kind']][1],reftext,strict=True))
        speed_table([(title,'关熵组',d['counts'][method])]+[(s,'参照组',d['counts'][k]) for k,s in names.items()])
        print()
        rows=[(s,d['pairs'][k]) for k,s in names.items()]
        contrast(rows)
        print('\n### 分任务净增成功局数\n')
        tasks(rows)
        print()
        if i==0:
            print('首行比较同一套固定风险抽样下，多训练 4,000 轮开熵阶段后的结果。第二行同起点、同预算，只改熵系数。'
                  '第三行还改变了风险模型的更新次数，单列作参照。\n')
        else:
            print('首行使用相同的 58,000 轮检查点、优化器、学习率、风险模型、抽样表和重启方式，'
                  '双卡种子为 68、69。第二行的原轨迹没有重启，环境历史和随机数流也不同。\n')
    print('## 58,000 轮重启后的首轮采样核验\n')
    print('两条重启训练在两张卡的首批开局、权重和初始观测摘要一致。下表为首次 PPO 更新前每张卡 32 步的逐步摘要核对。'
          '随机状态和实际动作分开比较，仿真数值变化也可能导致动作有差别。\n')
    print('| 进程种子 | 采样前随机状态相同 | 采样后随机状态相同 | 动作逐位相同 | 更新前随机状态相同 |')
    print('|---|---:|---:|---:|---|')
    for v in b['checks']['first_rollout']:
        print(f"| {v['seed']} | "+' | '.join(f'{32-len(v[k])}/32' for k in ('before','after','actions'))
              +f" | {'是' if v['update'] else '否'} |")
    explain_alignment(root,b)
    print('\n每条仅训练一次。五库反复用于开发，按 37,530 个初态槽配对重抽 5,000 次的区间没有覆盖训练波动，也没有多重校正。'
          '这两条训练不参与七种方法的排序。\n')
    print('[预定比较](COOLDOWN_CN.md) · [54,000 起点](cool65direct.json) · [58,000 起点](cool65reclose.json) · '
          '[逐局配对](cool_suite.py) · [训练核验](cool_audit.py) · [表格](cool_progress.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
