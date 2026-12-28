"""Report aligned outcomes from released clock measurements, separately at each noise level."""
from pathlib import Path
import sys
import numpy as np
from dense_stage_note import read,N,ci,heading,row,TASKS,AGED
from clock_compare import PAIRS,CODES,SEED

TAGS={'start':'84,000 轮起点','P':'原库从头走','D':'加份从头走','DR':'提前八步',
      'F':'提前四步','A':'按结局移位'}
POS={'start':0,'P':1,'D':3,'DR':6,'F':7,'A':8}
KEY={'start':'s84plain84','P':'plain','D':'deepbag','DR':'backdeep','F':'holdfour','A':'stepwise'}


def values(v):
    z=np.array([v[k] for k in ('by_task','safety','timeout')])
    assert z.shape==(3,5) and z.dtype.kind in 'iu' and (z>=0).all()
    assert (z.sum(0)==N//5).all() and z[0].sum()==v['success']
    return z


def collect(root,small):
    records={}
    if small:
        d=read(root/'clockScaled97.json')
        assert d['tests']==N and d['draws']==5000 and d['stage']=='clock'
        c=read(root/d['source'],d['sha'])
        assert c['trials']==N and c['slots']==37530 and c['scale']==.6
        assert c['order']==list(d['keys'].values())
        for m in CODES:
            key=d['keys'][m]
            assert key==('g78r3' if m=='start' else 'u97'+KEY[m]+'88')
            v=records[m,88]=values(c['totals'][key])
            assert v[0].sum()==d['successes'][m]
    else:
        d=read(root/'clockFull88.json')
        assert d['trials']==N and d['groups']==[[m,a] for m in CODES for a in AGED]
        counts=np.asarray(d['counts'])
        assert counts.shape==(3,5,24)
        for j,a in enumerate(AGED):
            f='clockPoint'+str(a)+'.json'
            c=read(root/f,d['inputs'][f])
            assert c['at']==a*1000 and c['trials']==N and c['slots']==37530
            prior=read(root/f'returnPoint{a}.json',c['controls'])
            assert prior['order']==c['order'][:7]
            for k in prior['order']:
                assert prior['totals'][k]==c['totals'][k]
            for i,m in enumerate(CODES):
                k=c['order'][POS[m]]
                assert k==('s84plain84' if m=='start' else 'w88'+KEY[m]+str(a))
                v=records[m,a]=values(c['totals'][k])
                assert np.array_equal(counts[:,:,i*4+j],v)
        assert all(np.array_equal(records['start',a],records['start',85]) for a in AGED)
    assert records['start',88][0].sum()==(101793 if small else 101378)
    assert d['seed']==SEED and d['slots']==37530
    return d,records


def checked(d,records,small):
    out=d['items']
    assert d['family']==len(out)==(9 if small else 45)
    for l,r in PAIRS:
        dif=[]
        k=l+'_'+r
        for a in ((88,) if small else AGED):
            delta=(records[l,a][0].sum()-records[r,a][0].sum())*100/N
            dif.append(delta)
            item=out[k if small else f'{k}_{a}']
            assert abs(item['pp']-delta)<1.e-10
        if not small:
            assert abs(out[k+'_mean']['pp']-np.mean(dif))<1.e-10
    def clear(k):
        x=out[k+'_mean']['joint']
        return x is not None and x[0]>0
    if not small:
        return (all(clear(s) for s in ('F_DR','F_D')),
                all(clear(s) for s in ('A_DR','A_F','A_D')))


def report(root,small):
    d,rec=collect(root,small)
    result=checked(d,rec,small)
    ages=(88,) if small else AGED
    def hits(m,a):
        return int(rec[m,a][0].sum())
    met=[f'{m} 第 {a},000 轮' for m in ('F','A') for a in ages if N-hits(m,a)<=102]
    print('# '+('重开时点对照，单列第 88,000 轮六成噪声' if small else '提前四步和按结局改变重开时点的装配成功率'))
    if met:
        print('\n'+'、'.join(met)+'的失败数已低至 102 局或更少。需另用独立初态确认。')
    else:
        print('\n两个新组所测各点的失败数都超过了 102 局。')
    if result is not None:
        for label,ok in zip(('固定提前四步相对提前八步和加份从头走','按结局移位相对两个固定时点和加份从头走'),result):
            print('\n'+label+('，四点平均成功率的差值下界均大于零。' if ok else '，四点平均成功率未达到预设的领先条件。'))
    print('\n[事前方案](RETRY_CLOCK_CN.md)以同一 84,000 轮策略为起点。P 只延长训练。D 在任务内把额外七倍的初态份额优先给历史上有过成败变化的初态。DR、F、A 在 D 的基础上，有存档时以一半概率从上次完整开局发生安全失败前重开，保留原局时限。DR 提前八步，F 提前四步，A 从提前四步开始，由指定局结局在二、四、八步之间移动。保持开熵训练。')
    print('\n'+('各模型八维动作标准差均乘 0.6。单列末点，与原噪声结论分开。' if small else '按各检查点原始动作噪声评测。起点只测一次，四个比较点复用同一结果。'))
    print('\n## 逐点结局\n')
    heading(['训练数据','千轮','成功率','成功','安全失败','纯超时','失败合计'])
    for m in ('start','P','D','DR','F','A'):
        for a in ((88,) if m=='start' else ages):
            s,l,t=map(int,rec[m,a].sum(1))
            row([(TAGS[m] if m=="start" else m+" "+TAGS[m]),84 if m=='start' else a,f'{100*s/N:.3f}%',s,l,t,l+t])
    print('\n## 配对成功率差\n')
    print(f"每点五库共 {N:,} 局。同库同任务内按初态槽共同重抽 5,000 次。单位为百分点，方括号为 {d['family']} 项同时 95% 区间，只覆盖评测初态变化。\n")
    if small:
        heading(['左组减右组','净增局数','成功率差'])
        for l,r in PAIRS:
            row([l+'−'+r,hits(l,88)-hits(r,88),ci(d['items'][l+'_'+r])])
    else:
        heading(['左组减右组','四点平均差','每点平均净增局数'])
        for l,r in PAIRS:
            diff=np.mean([hits(l,a)-hits(r,a) for a in ages])
            row([l+'−'+r,ci(d['items'][l+'_'+r+'_mean']),f'{diff:+.2f}'])
        print('\n### 四点分别比较\n')
        heading(['左组减右组']+[str(a)+',000' for a in ages])
        for l,r in PAIRS:
            row([l+'−'+r]+[ci(d['items'][f'{l}_{r}_{a}']) for a in ages])
    print('\n## 分任务净增成功数\n')
    print('只描述两个新组相对固定八步组的结果。\n')
    heading(['比较','千轮',*TASKS,'合计'])
    for m in ('F','A'):
        for a in ages:
            delta=rec[m,a][0]-rec['DR',a][0]
            assert delta.sum()==hits(m,a)-hits('DR',a)
            row([m+'−DR',a,*delta.tolist(),int(delta.sum())])
    f='clockScaled97.json' if small else 'clockFull88.json'
    print(f'\n[逐项数据]({f}) · [汇总程序](clock_note.py)')


if __name__=='__main__':
    assert sys.argv[2] in ('full','cool')
    report(Path(sys.argv[1]),sys.argv[2]=='cool')
