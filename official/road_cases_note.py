"""Prespecified descriptive follow-up of the fixed 100k, 60%-noise list. Never select a checkpoint."""
import json,sys
from pathlib import Path
import numpy as np

AGES=(100,104,108,112,116)
ORDER=('P','DR','A')
NAMES={'P':'原库','DR':'固定提前八步','A':'按上次成败调整'}
TITLES=('同模型同噪声另一次成功','同噪声换模型才见成功','十万轮只在原噪声成功',
        '仅早期记录见过成功','旧记录未见成功')
INITIAL=[102004,292,55,4,8,37]
TOTAL=102400


def checked(d,age):
    assert d['age']==age and d['ages']==list(AGES) and d['order']==list(ORDER)
    assert d['trials']==TOTAL and d['slots']==37530 and len(set(d['source']))==15
    assert d['categories']==['ok','force','outside','speed','timeout']
    for t in ORDER:
        x=d['rows'][t]
        y=x['own']
        C=np.array(y['table'])
        M=np.array(x['against_A100'])
        assert C.shape==(5,5) and M.shape==(6,5) and M.sum(1).tolist()==INITIAL
        assert (C>=0).all() and (M>=0).all() and np.array_equal(C.sum(0),M.sum(0))
        assert C[1:,0].sum()==y['recover'] and C[0,1:].sum()==y['loss']
        assert y['repeat']==C[1:,1:].sum() and y['failed']==C[:,1:].sum()
        assert y['recover']-y['loss']==y['delta']
        assert len(x['ids'])==11
        arr=[v for k in x['ids'].values() for v in k['results']]
        assert len(arr)==37 and np.array_equal(np.bincount(arr,minlength=5),M[-1])
        for v in x['ids'].values():
            assert len(v['n'])==len(v['results']) and all(0<n<=375 for n in v['n'])
        if t=='A':
            assert y['recover']==M[1:,0].sum() and y['loss']==M[0,1:].sum() and y['delta']==396-y['failed']
        if age==100:
            assert y['recover']==y['loss']==0 and M[-1,0]==0
    return d


def display(data):
    keys=sorted(data[100]['rows']['A']['ids'])
    def item(a,t):
        return data[a]['rows'][t]
    def results(a,t,k):
        return np.array(item(a,t)['ids'][k]['results'])
    def matrix(a,t):
        return np.array(item(a,t)['against_A100'])
    assert len(keys)==11
    assert len(set(v for a in AGES for v in data[a]['source']))==75
    for a in AGES:
        assert data[a]['patterns']==data[100]['patterns']
        for t in ORDER:
            assert keys==sorted(item(a,t)['ids'])
            assert np.array_equal(np.array(item(a,t)['own']['table']).sum(1),
                                  np.array(item(100,t)['own']['table']).sum(1))
    wins={}
    for k in keys:
        w=np.stack([[results(a,t,k)==0 for a in AGES[1:]] for t in ORDER])
        assert not any((results(100,t,k)==0).any() for t in ORDER)
        wins[k]=w
    anywin=[k for k in keys if wins[k].any()]
    ever=sum(int(v.any((0,1)).sum()) for v in wins.values())
    latest=item(116,'A')['own']
    print('# 继续训练后，原来失败的初态能成功吗？')
    print()
    print(f"十万轮六成推理噪声下，按上次成败调整重开时点的模型有 396 次失败。"
          f"到 11.6 万轮，同组在原试次里救回 {latest['recover']} 次，同时有 {latest['loss']} 次原成功转失败。"
          f"净增成功 {latest['delta']:+d} 次，成功率为 {100*(1-latest['failed']/TOTAL):.4f}%。")
    print()
    print(f"旧记录中从未找到成功的 11 个初态、37 个试次，后续三组四个时点合计有 **{len(anywin)} 个初态、{ever} 个原试次** 至少成功过一次。"
          "这是跨模型、跨时点取并集，不能算成单一模型的成功率。")
    print()
    print('## 同组同试次，与十万轮逐一比较')
    print()
    print('每一行均从本组十万轮出发，固定原五库 102,400 次，按同一库、同一初态、同一轮和同一道配对。三组都是六成噪声。持续失败表示两个时点都失败，中间可能成功过。')
    print()
    print('|组别|千轮|原失败转成功|原成功转失败|持续失败|净增成功|本次失败|')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for t in ORDER:
        for a in AGES[1:]:
            y=item(a,t)['own']
            print(f"|{NAMES[t]}|{a}|{y['recover']}|{y['loss']}|{y['repeat']}|{y['delta']:+d}|{y['failed']}|")
    print()
    print('## 396 次旧失败，哪些被同组救回')
    print()
    print('按十万轮复查时能找到的成功记录，依表中次序分类，每次只入一行。后四列是每个时点在这批原失败中的成功次数。没有把后续结果用回分组。')
    print()
    print('|原记录|原失败|104 千轮|108 千轮|112 千轮|116 千轮|')
    print('|---|---:|---:|---:|---:|---:|')
    for i,label in enumerate(TITLES,1):
        print('|'+label+'|'+str(INITIAL[i])+'|'+'|'.join(str(matrix(a,'A')[i,0]) for a in AGES[1:])+'|')
    print('|合计|396|'+'|'.join(str(item(a,'A')['own']['recover']) for a in AGES[1:])+'|')
    print()
    print('## 11 个初态的复查记录')
    print()
    print('沿用原编号。每格按 104、108、112、116 千轮顺序列出成功次数，分母是该初态每次评测的原试次。最右列统计至少有一次成功的不同原试次。')
    print()
    print('|编号|原试次|原库|固定提前八步|按成败调整|曾成功试次|')
    print('|---|---:|---|---|---|---:|')
    for k in keys:
        w=wins[k]
        print('|'+k+'|'+str(w.shape[2])+'|'+'|'.join('、'.join(map(str,v)) for v in w.sum(2))+'|'+str(w.any((0,1)).sum())+'|')
    print()
    for k in ['R02','R06','R08']:
        a=[item(age,t)['ids'][k] for age in AGES[1:] for t in ORDER]
        flags=np.array([q['results'] for q in a])
        step=np.array([q['n'] for q in a])
        print(f"- {k} 追加 {flags.size} 次，其中成功 {(flags==0).sum()} 次，首步超力 {((flags==1)&(step==1)).sum()} 次，越界 {(flags==2).sum()} 次。")
    print()
    print('整张名单在新时点结果出来前固定。出现成功说明该初态在相关仿真条件下存在完成的例子。继续失败不能证明任何动作都会失败。此表用于追查场景，不调整正式成功率，不改变长训的判据。')


if __name__=='__main__':
    folder=Path(sys.argv[1])
    display({a:checked(json.loads((folder/f'roadCases{a}.json').read_bytes()),a) for a in AGES})
