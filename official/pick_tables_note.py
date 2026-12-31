"""Reconcile both samplers on each physical rollout and state exactly what is held fixed."""
import sys
from pathlib import Path
import numpy as np
from dense_stage_note import TASKS,read
from pick_tables import digest,TAGS,ROWS,WIDTH,TICKS


def row(*x):
    print('| '+' | '.join(map(str,x))+' |')


def head(*x):
    row(*x)
    row(*(['---']*len(x)))


def evidence(root,k):
    x=read(root/f'crossLaw118{k}.json')
    use=read(root/f'useLaw118{k}.json')
    assert x['start']==use['start']==k
    for name,h in {**x['files'],**use['files']}.items():
        assert digest(root/name)==h
    assert x['program']==use['calculator']==digest(root/'pick_tables.py')
    assert use['program']==digest(root/'pick_table_usage.py')
    w,r=(np.array(x['proposals'][m]['mass']) for m in 'WR')
    for c,m in TAGS.items():
        f=m.capitalize()+f'GrowplainS{k-4}U2000.json'
        assert x['files'][f]==use['files'][f]
        total=read(root/f)['total']
        d=x['streams'][c]
        assert d['starts']==d['done']+8192 and d['done']==total['completed']
        assert all(d['rows'][key]['count']==total[key] for key in ROWS)
        assert total['steps']==TICKS*WIDTH*2==total['selected']*4
        d['usage']=u=use['rows'][c]
        assert u['picked']==total['selected_failures']<=total['failed']
        assert 0<u['normalized_ess']<=u['picked'] and 0<u['weighted_ess']<=u['picked']
        y=d['rows']['failed']
        own=np.asarray(total['by_task'])[:,2]/d['starts']
        delta=np.array(y['task_raw'])
        z1,z2=(own,own-delta) if c=='W' else (own+delta,own)
        raw=y['raw']['scores']
        np.testing.assert_allclose([z1.sum(),z2.sum()],[raw['W'][0],raw['R'][0]],rtol=1.e-10)
        share=(w-r)*(z1/w+z2/r)/2
        within=(w+r)*(z1/w-z2/r)/2
        np.testing.assert_allclose(delta,share+within,atol=1.e-12)
        d['task_mix']=share
        d['within']=within
        d['ratio']=4*u['weight']/(d['starts']*raw['target'][0])
    if k==84:assert x['tv']['W_R']==0 and x['change']['failed']['table']==0
    return x


def span(a):
    v,b,c=np.array(a)*10000
    return f'{v:+.2f} [{b:+.2f}, {c:+.2f}]'


def window(k):
    return f'{k+1}–{k+2}'


def render(root,end):
    assert end in (88,92)
    data={k:evidence(root,k) for k in range(84,end,2)}
    print(f'# 训练到 {end} 千轮，挑片段和挑开局分别改变了什么？')
    print()
    r=data[86]
    z=r['change']['failed']
    print(f'在第 87–88 千轮，按优势挑片段组（W）每万次训练开局比随机挑片段组（R）多记了 {1.e4*z["delta"]:.2f} 次失败。'
          f'将差值按两个换表顺序平均，开局表贡献 {1.e4*z["table"]:+.2f} 次，'
          f'相同开局表下两组训练记录的差贡献 {1.e4*z["elsewhere"]:+.2f} 次。'
          '两组开局难度不同，直接比较训练失败次数会看反方向。')
    print()
    print('每轮都先走完四份数据，用其中一份的行数更新。开局前按预测失败风险选初态，采完后再选 32 步片段。'
          '前两千轮两组共用同一张开局表，之后每组按各自的轨迹刷新。以下只在原来的训练记录上换算，不影响模型和评测。')
    print()
    print('## 训练失败次数的差从哪里来')
    print()
    print('单位为每万次抽取初态记下的失败数。前两列来自全部实走数据，含尚未收尾的开局。'
          '“同表差”把两组都换算到 W 表求差，再都换算到 R 表求差，最后取平均。'
          '它包含策略、状态和训练历史的差异。表差加同表差在舍入前等于原差。最后两列把各组都折回每项任务等权、任务内每个初态等权。')
    print()
    head('千轮','W 原数','R 原数','原差','表差','同表差','W 折回','R 折回')
    for k,x in data.items():
        f=x['change']['failed']
        r=[x['streams'][c]['rows']['failed']['raw']['scores'] for c in 'WR']
        row(window(k),*[f'{1.e4*y[c][0]:.2f}' for c,y in zip('WR',r,strict=True)],
            *[f'{1.e4*f[z]:+.2f}' for z in ('delta','table','elsewhere')],*[f'{1.e4*y["target"][0]:.2f}' for y in r])
    print()
    print('## 从 R 的开局表换成 W 的开局表')
    print()
    print('每行固定一组已经采完的记录。在该记录上计算 W 表减 R 表，均按每万次初态抽取计。'
          '两卡每段各有 4,096 个末尾开局未结束，包含已经抽出但还没执行第一步的开局。点数按未记失败处理。'
          '方括号给出对这 8,192 个开局任意补填成败的逐项最小值、最大值，只约束收尾缺失，**不是统计置信区间**。')
    print()
    head('千轮','记录','总失败差','安全失败差','纯超时差','校正后方差差')
    for k,x in data.items():
        for c,d in x['streams'].items():
            z=d['rows']
            row(window(k),c,*[span(z[a]['raw']['diffs']['W_R']) for a in ROWS],span(z['failed']['second']['diffs']['W_R']))
    print()
    print('表差还可以拆成两项。第一项只换五种任务的概率份额，第二项只换各任务内的选取概率，两个替换顺序取平均。'
          '下表再对两组记录取平均。最后五列只列任务内的贡献，单位仍为每万次开局多记的失败数。')
    print()
    head('千轮','任务份额','任务内合计',*TASKS)
    for k,x in data.items():
        within=np.mean([d['within'] for d in x['streams'].values()],0)
        mix=np.mean([sum(d['task_mix']) for d in x['streams'].values()])
        assert abs(sum(within)+mix-x['change']['failed']['table'])<1.e-10
        row(window(k),*[f'{v*1.e4:+.2f}' for v in (mix,within.sum(),*within)])
    print()
    print('## 采完以后，更新实际用了哪些失败')
    print()
    print('每组每段共采 2,097,152,000 行，保留 524,288,000 行。只数失败终止那一行。'
          '前缀是否入选、它对其他训练行的优势影响都没有算在这里。'
          '校正比为入选失败行校正后权重之和的四倍，除以全池失败行的原始权重之和，1 表示该段正好还原。')
    print()
    head('千轮','组','全池失败','其中入选','保留比例','校正比','等效行数')
    for k,x in data.items():
        for c,d in x['streams'].items():
            u=d['usage']
            n=d['rows']['failed']['count']
            row(window(k),c,f'{n:,}',f'{u["picked"]:,}',f'{u["picked"]/n:.2%}',f'{d["ratio"]:.4f}',f'{u["weighted_ess"]:,.0f}')
    print()
    err=max(abs(val-1) for x in data.values() for s in x['streams'].values() for val in s['check_mass'].values())
    print(f'作为换算核对，各段在两张新表、起点表及目标分布下，所有抽取的平均概率比与 1 的最大偏差为 {err:.6f}。')
    print()
    print('等效行数是校正后失败行权重总和的平方除以权重平方和，只描述权重分散。'
          '重复开局和连续训练记录会有关联，不能据此推算独立样本数或梯度方差。')
    print()
    print('## 换算方法与适用范围')
    print()
    print('原训练表为 q，替代表为 v，目标分布为 p。一次抽取的初态记为 i，失败记为 F。'
          '按每次真实抽取平均，换表后的失败次数用 F × vᵢ/qᵢ 估算。'
          '若还按 pᵢ/vᵢ 校正，二阶矩用 F × pᵢ²/(qᵢvᵢ) 估算。两表目标均值相同，比较方差时均值平方抵消。'
          '收尾范围直接按同一开局两种系数之差的正负算，避免把同一次失败当成两次。')
    print()
    print('这是对训练过程中实际出现的抽取机会做一次替换。没有推演换表后未来策略和开局次数怎样变化。'
          '“方差差”指单个开局对目标失败率的加权估计量方差之差乘以 10,000，不代表梯度方差。'
          '片段入选后的权重按原值除以四倍入选概率，表中未再乘后续训练批次的归一化系数。')
    print()
    print('[逐槽比较](pick_tables.py) · [终止行核对](pick_table_usage.py) · [有限分布验证](test_pick_tables.py) · [生成表格](pick_tables_note.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]),int(sys.argv[2]))
