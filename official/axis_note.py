"""Read back each tested source and cross-check the three-factor attribution."""
from pathlib import Path
import sys,hashlib,json
from swap_note import records
from bridge_note import table,row,rate,N,CARDS
from beta_note import BETA

CASES=('old','mean','four','mfour','other','mother','scale','new')
NAMES=('fnhb114','fnhd114','fnhz114','fnhb120','fnhd120')
LABEL=('均值','第四维','其余七维')


def read(folder):
    s=records(folder,'all')
    d=json.loads((folder/'axisResult144.json').read_bytes())
    assert hashlib.sha256((folder/'meanScale144all.json').read_bytes()).hexdigest()==d['ref']
    assert d['old']==s['old'] and set(d['files'])==set(NAMES)
    for n,e in d['files'].items():
        assert {'sha':e['sha'],'swap':e['swap']}==s['files'][n]
        for c in ('mean','scale','new'):
            assert s['rows'][n][c]==d['rows'][n][c]
        raw=json.loads((folder/f'bridge{n}.json').read_bytes())['records']['test']['new']
        assert set(e['axis'])=={'four','mfour','other','mother'}
        for code,proofs in e['axis'].items():
            assert [p['spec']['card'] for p in proofs]==CARDS[2:]
            for r,p in zip(raw,proofs,strict=True):
                a,b=r['spec'],p['spec']
                assert r['initial']==p['initial'] and b['code']==code and b['version']=='axis144a'
                assert all(a[k]==b[k] for k in ('card','seed','bank','source','old','new','risk','factor','grid','lock'))
                assert a['implementation']==b['parent']
                mi=int(code.startswith('m'))
                fi=int(code.endswith('four'))
                assert b['mean_from']==a['new' if mi else 'old']
                assert b['fourth_from']==a['new' if fi else 'old']
                assert b['other_from']==a['old' if fi else 'new']
                assert p['new']==mi*p['actions'] and p['switches']==0
                for j in range(8):
                    orig=fi if j==3 else 1-fi
                    assert p['scales'][mi][j]==r['scales'][orig][j]
                    assert p['scales'][1-mi][j]==r['scales'][1-orig][j]
            assert list(map(sum,zip(*(p['counts'] for p in proofs),strict=True)))==d['rows'][n][code]['summary']['counts']
    return d


def display(d):
    assert d['seed']==144325 and d['draws']==5000 and d['stats']['family']==85
    assert set(d['rows'])==set(NAMES)
    base=d['old']['counts'][0]
    assert sum(d['old']['counts'])==N
    used=set()
    def line(n,k,v):
        key=n+'_'+k
        a=d['stats']['items'][key]
        assert key not in used and abs(a['pp']*1024-v)<1.e-8
        used.add(key)
        ci='不可估' if a['joint'] is None else ', '.join(f'{z*1024:+.1f}' for z in a['joint'])
        return f'{v:+.1f} [{ci}]'
    def label(n):return n[4:],BETA[n[:4]]
    def count(n,k):
        if not k:return base
        t=d['rows'][n][CASES[k]]
        assert sum(t['summary']['counts'])==N and t['old']['net']==t['summary']['counts'][0]-base
        return t['summary']['counts'][0]
    print('# 第四维的动作噪声在成功率变化中占多少？\n')
    print(f'只看每小批重新按梯度二范数抽样的组。起点为 113,000 轮，同卡五库 102,400 局成功 {base:,} 局，成功率 {rate(base)}。固定 0.4 倍噪声，比较均值、第四维标准差、其余七维标准差的八种组合。以下均为测试时临时替换，正式训练、路由和模型排名保持原样。\n')
    print('## 六种替换顺序的平均贡献\n')
    print('单位为净多成功的局数。正数表示把这一项换成续训模型的值后多成功，负数表示少成功。前三项按未舍入值相加，恰好等于总变化。\n')
    table('千轮','熵系数','均值','第四维','其余七维','总变化')
    pieces=[]
    for n in NAMES:
        x=[count(n,i) for i in range(8)]
        vals=[]
        for i,t in enumerate(('mean','four','other')):
            h=2**i
            vs=[x[j+h]-x[j] for j in range(8) if not j&h]
            z=(2*vs[0]+vs[1]+vs[2]+2*vs[3])/6
            vals.append(line(n,t,z))
            bits=[u for u in range(3) if u!=i]
            pairs=[line(n,f'{t}_{j}',v) for j,v in zip([0,2**bits[0],2**bits[1],7-h],vs,strict=True)]
            pieces.append((*label(n),LABEL[i],*pairs))
        row(*label(n),*vals,line(n,'total',x[7]-x[0]))
    print('\n## 另外两项先换或后换，结果是否一样？\n')
    print('把另外两项按「均值、第四维、其余七维」的原顺序排成甲、乙。例如替换第四维时，甲为均值，乙为其余七维。下列四种背景在平均贡献中的权重依次为 2/6、1/6、1/6、2/6。\n')
    table('千轮','熵系数','替换项','都没换','只换甲','只换乙','都换过')
    for r in pieces:row(*r)
    print('\n## 将噪声合并计算与拆开计算的差异\n')
    print('先按「八维噪声整体」计算两种替换顺序下的均值贡献，再按三项分别替换。前一数值减后一数值等于三项交互量的六分之一。该项衡量均值与第四维的交互在其余七维发生变化后又改变了多少。\n')
    table('千轮','熵系数','只换第四维成功率','全换后成功率','合并时均值贡献','拆开时均值贡献','三项交互量')
    for n in NAMES:
        a,b,c,e,f,g,h,j=[count(n,k) for k in range(8)]
        full=j-e-g-h+b+c+f-a
        m=(b-a+j-h)/2
        split=(2*(b-a)+e-c+g-f+2*(j-h))/6
        assert abs(m-split-full/6)<1.e-9
        row(*label(n),rate(c),rate(j),f'{m:+.1f}',f'{split:+.1f}',line(n,'triple',full))
    assert used==set(d['stats']['items'])
    print('\n85 项净差在同库、同任务内按 37,530 个初态配对重抽 5,000 次，方括号为 95% 同时区间。仅反映这批评测初态的波动。均值包含观测标准化，噪声取自各自训练模型。仿真自身也会波动，换标准差的效果不能直接外推到训练时调节熵系数。')


if __name__=='__main__':display(read(Path(sys.argv[1])))
