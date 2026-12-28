"""Summarize held-out launch decisions without conditioning on subsequent reuse."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from choice_index import MEASURES,GROUP,PROBS,compare

TASK=['大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45']
GROUP_ZH=['还没有','一次','全成功','有成有败','全失败']
TAG={'backmild':('84–88 千轮',80),'stayback':('88–92 千轮',82),'lateback':('88–92 千轮首次重开',82)}
N=4000


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p,tag):
    name,seed=TAG[tag]
    a=p/f'choice97{tag}{N}.json'
    b=p/f'choiceTime97{tag}{N}.json'
    r=p/(tag.capitalize()+f'GrowplainS{seed}U{N}.json')
    d=json.loads(a.read_bytes())
    v=json.loads(b.read_bytes())
    assert v['name']==a.name and v['sha']==sha(a) and d['sha']==sha(r)
    for z in (d,v):
        assert z['arm']==tag and z['updates']==N and z['fields']==MEASURES and z['groups']==GROUP
    assert [rank['seed'] for rank in d['ranks']]==[seed,seed+1]
    assert all(sha(p/k)==s for k,s in d['inputs'].items())
    assert sha(p/'choice_age.py')==v['script'] and d['probs8']==PROBS
    assert v['upper']==[8,16,32,64,128,256,349]
    starts=sum(rank['starts'] for rank in d['ranks'])
    steps=sum(rank['steps'] for rank in d['ranks'])
    t={k:np.sum([rank['raw'][k] for rank in d['ranks']],axis=0) for k in ('all','first','ready')}
    age=np.asarray(v['raw'])
    assert age.shape==(7,5,5,2,10) and (age>=0).all()
    assert np.array_equal(age.sum(0),t['all'])
    for k,z in t.items():
        assert z.shape==(5,5,2,10) and (z<=t['all']).all()
        assert (z[...,0].sum()<=starts and z[...,5].sum()<=steps)
        compare(z,PROBS['baseline'])
    assert not t['first'][:,1:].any() and not t['ready'][:,:2].any()
    assert (t['first']+t['ready']<=t['all']).all()
    assert d['actions']=={k:compare(t['all'],e) for k,e in PROBS.items()}
    return name,t,age,d['actions'],starts,steps,a.name,b.name


def pc(v,n):
    return f'{100*v/n:.2f}%' if n else '—'


def table_head(label):
    print(f'| {label} | 从头走次数 | 从头成功率 | 读档次数 | 读档成功率 | 读档早败 | 读档晚败 | 读档超时 | 平均步数，从头 / 读档 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')


def table_row(key,pair):
    x,y=pair
    def avg(z):
        return f'{z[5]/z[0]:.1f}' if z[0] else '—'
    print(f'| {key} | {x[0]:,} | {pc(x[1],x[0])} | {y[0]:,} | {pc(y[1],y[0])} | {y[2]:,} | {y[3]:,} | {y[4]:,} | {avg(x)} / {avg(y)} |')


def section(z):
    name,t,age,actions,n,steps,a,b=z
    panel=t['all'].sum(0)
    first=t['first'].sum(0)
    ready=t['ready'].sum(0)
    total=panel.sum(0)[1]
    ff=panel[4,1]
    gear=age[-1,0,4,1]
    print(f'## {name}\n')
    print(f'本段完整观察了 {n:,} 个训练开局、{steps:,} 步。其中 {panel[...,0].sum():,} 次有可用存档，实际读档 {total[0]:,} 次。'
          f' [抽签记录]({a}) · [剩余时限]({b})\n')
    table_head('抽签时的重开历史')
    for k,h in enumerate(GROUP_ZH):
        table_row(h,panel[k])
    print(f'\n全失败档占读档次数的 {pc(ff[0],total[0])}，占读档早败的 {pc(ff[2],total[2])}，'
          f'占读档总步数的 {pc(ff[5],total[5])}，占所有完整开局步数的 {pc(ff[5],steps)}。\n')
    print('### 减少重复计数的影响\n')
    table_head('每份存档只取一次')
    table_row('第一次机会',first[0])
    for i in range(2,5):
        table_row('首次已有两次及以上结果，'+GROUP_ZH[i],ready[i])
    print('\n同一存档在这两种比较里各至多出现一次。第二种只要求抽签前已完成至少两次重开，两个比较的样本构成不同。\n')
    print('### 只看全失败档\n')
    table_head('任务')
    for task,pair in zip(TASK,t['all'][:,4],strict=True):
        table_row(task,pair)
    print()
    table_head('若读档，还可走几步')
    for length,pair in zip(['8','9–16','17–32','33–64','65–128','129–256','257–349'],age[:,:,4].sum(1),strict=True):
        table_row(length,pair)
    print(f'\n两边都按抽签前存档的剩余步数分层。从头走会恢复完整时限。'
          f'还剩 257–349 步的大齿轮就有 {gear[2]:,} 次读档早败，占全失败档早败的 {pc(gear[2],ff[2])}、'
          f'所有读档早败的 {pc(gear[2],total[2])}。这些大齿轮读档的整局用时只占读档总步数的 {100*gear[5]/total[5]:.3f}%。\n')
    print('### 仅改变当次抽签的折算量\n')
    print('| 读档概率调整 | 预期读档次数 | 其中有成有败 | 成功变化 | 早败变化 | 晚败变化 | 超时变化 | 总步数变化 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for title,key in [('保留一半','baseline'),('少读全败，多读混合','failed'),('少读全败和全胜，多读混合','both')]:
        v=actions[key]
        r=np.asarray(v['reads8'])/8
        diff=np.asarray(v['delta8']).sum((0,1))/8
        assert diff[0]==diff[1:5].sum()==0 and diff[5]==sum(diff[6:])
        events=' | '.join(f'{x*10000/n:+.2f}' for x in diff[1:5])
        print(f'| {title} | {r.sum()*10000/n:.2f} | {r[:,3].sum()*10000/n:.2f} | {events} | {diff[5]/steps*100:+.3f}% |')
    print('\n前六列数值都按每万次完整开局折算。最后一列用本段完整开局的实走步数作分母。只动这次抽签，从此往后保持原分配规则。\n')


def run(p,mode):
    assert mode in ('main','check')
    records=[load(p,k) for k in (['backmild','stayback'] if mode=='main' else ['lateback'])]
    if mode=='main':
        print('# 哪些失败存档反复重开，仍很少成功？\n')
        print('从安全失败前八步重新开始时，最难的那一小类值得单列。两段训练中，同份存档此前已重开至少两次且全败，再次读档的成功率仅约 5%–6%。即使还有超过 256 步可用，也经常在前八步再次安全失败。\n')
        print('这类存档耗费的步数少，少读它们能直接省下的仿真时间有限。若把有成有败档的读档概率从一半提到 7/8，在第二段相同的抽签机会下，每万次开局预期能多练这类存档约 292 次。是否能提高从原始状态开始的五库成功率，还要用训练对照检验。\n')
    else:
        print('# 另一条训练线首次开放重开时，哪些存档最难？\n')
        print('沿用[前两段的分组](READ_CHOICE_RESULT_CN.md)，取 88 千轮以前未使用重开的另一条训练线。只读已有日志，同一份存档在本段之前没有重开历史。\n')
    print('## 口径\n')
    print('只计本段还剩至少 350 个仿真步的开局。对抽签前有存档的开局，原规则独立地以一半概率从头走，一半概率读档。只计严格早于本次抽签已结束的重开，每次写入独立编号。全胜、混合、全败均要求至少有两次已有结果。纯超时也算失败。早败和晚败分别指本次启动后第 1–8 步和第 9 步起的安全失败。表内的率都是该行该开局方式自己的比例。\n')
    print('两种新分配都保持前两类的一半概率，让混合档按 7/8 读档，全败档按 1/8 读档。全胜档分别按 1/2 和 1/8 读档。按[预先记下的单次比较](READ_CHOICE_CN.md)折算，已知抽签概率直接给出期望读档数。结果和步数用本次实际抽签估计。反复出现的同份存档、同批训练及前后策略有关联，以下只报描述值。\n')
    for record in records:
        section(record)
    print('## 如何解释\n')
    print('读档把开局移到离一次历史失败很近的位置，还会缩短可用时间。它改变了练习的内容。早败多本身无法判断这些开局的学习价值。长期改规则会影响后面的存档、开局数和策略，不能将单次折算量当作整段预测，也不能把它当成梯度方差降幅。')


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
