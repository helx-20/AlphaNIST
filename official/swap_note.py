"""Display the two orders of the same paired action-parameter replacement."""
import json,sys,hashlib
from pathlib import Path
from bridge_note import row,table,rate,N
from beta_note import LABEL,BETA,OPEN,ZERO,LOW
from bridge_note import CARDS,check


def records(folder,tag):
    z=json.loads((folder/f'meanScale144{tag}.json').read_bytes())
    assert set(z['files'])==set(z['rows'])
    for n,e in z['files'].items():
        f=folder/f'bridge{n}.json'
        assert e['sha']==hashlib.sha256(f.read_bytes()).hexdigest()
        d=json.loads(f.read_bytes())
        check(d,n[:4],int(n[4:]))
        assert z['old']==d['test']['groups']['old']
        assert z['rows'][n]['new']['summary']==d['test']['groups']['new']
        assert z['rows'][n]['new']['old']==d['test']['paired']['new_old']
        for c in ('mean','scale'):
            a=e['swap'][c]
            assert [p['spec']['card'] for p in a]==CARDS[2:]
            for raw,swap in zip(d['records']['test']['new'],a,strict=True):
                assert raw['initial']==swap['initial'] and raw['scales']==swap['scales'][::-1]
                assert all(raw['spec'][k]==swap['spec'][k] for k in ('card','seed','bank','source','old','new','risk','factor','lock'))
                assert swap['spec']['code']==c and swap['spec']['parent']==raw['spec']['implementation']
                assert swap['new']==(0 if c=='scale' else swap['actions'])
                assert swap['switches']==0
            assert list(map(sum,zip(*(p['counts'] for p in a),strict=True)))==z['rows'][n][c]['summary']['counts']
    return z


def display(z,tag):
    assert z['seed']==144319 and z['draws']==5000
    ages=[114,120] if tag=='all' else [int(tag[:3])]
    vs=[(v+str(a),v,a) for a in ages for p in zip(OPEN,LOW,ZERO,strict=True)
        for v in p if (a==114 or v not in ZERO) and
        (len(tag)<4 or tag[3]=='o' and v in OPEN or v.endswith(tag[3]))]
    assert {n for n,_,_ in vs}==set(z['rows'])
    assert z['stats']['family']==len(vs)*8
    base=z['old']['counts'][0]
    assert sum(z['old']['counts'])==N
    def count(n,c):
        r=z['rows'][n][c]
        assert sum(r['summary']['counts'])==N and r['summary']['counts'][0]==base+r['old']['net']
        return r['summary']['counts'][0]
    used=set()
    def diff(n,k,v):
        x=z['stats']['items'][n+'_'+k]
        assert abs(x['pp']*1024-v)<1.e-6
        used.add(n+'_'+k)
        m=f'{v:+,.1f}' if v!=int(v) else f'{int(v):+,d}'
        if x['joint'] is None:return m+' [不可估]'
        lo,hi=x['joint']
        return m+f' [{lo*1024:+.1f}, {hi*1024:+.1f}]'
    def label(v,a):return a,LABEL[v],BETA[v]
    print('# 续训改变了动作均值和噪声，哪一项影响成功率更多？\n')
    print(f'固定 113,000 轮起点模型，五库 102,400 局成功 {base:,} 局（{rate(base)}）。把续训模型的动作均值与八维标准差分开替换，四种组合都使用 0.4 倍动作噪声。这里只看全程同一策略的表现，正式的按步路由结果保持原样。\n')
    print('只换均值会同时带上相应模型的观测标准化。只换噪声会保留起点模型的动作均值和观测标准化。交叉组合用于解释变化，不列入正式最佳成绩。\n')
    table('千轮','训练方法','熵系数','只换均值','只换噪声','两者都换','相对起点净成功差')
    for n,v,a in vs:
        m,s,t=[count(n,c) for c in ('mean','scale','new')]
        row(*label(v,a),rate(m),rate(s),rate(t),diff(n,'total',t-base))
    print('\n## 对两个替换顺序取平均\n')
    print('动作均值的贡献取先换均值和后换均值的净成功差均值，噪声同理。两项加回实际净差。交互项为两项一起换时的净差，减去两项单独换时的净差之和。交互项为正表示一起换时表现比单独效果相加更好。数值为折算局数。\n')
    table('千轮','训练方法','熵系数','均值贡献','噪声贡献','交互项')
    for n,v,a in vs:
        m,s,t=[count(n,c) for c in ('mean','scale','new')]
        row(*label(v,a),diff(n,'mean_avg',(m-base+t-s)/2),diff(n,'scale_avg',(s-base+t-m)/2),
            diff(n,'interaction',t-m-s+base))
    print('\n## 改变顺序后，结论是否一致？\n')
    table('千轮','训练方法','熵系数','先换均值','后换均值','先换噪声','后换噪声')
    for n,v,a in vs:
        m,s,t=[count(n,c) for c in ('mean','scale','new')]
        row(*label(v,a),diff(n,'mean_first',m-base),diff(n,'mean_last',t-s),
            diff(n,'scale_first',s-base),diff(n,'scale_last',t-m))
    assert used==set(z['stats']['items'])
    print('\n## 区间和适用范围\n')
    print(f"表中 {len(used)} 项按库、任务对 37,530 个初态分层，保留同一初态的重复试次及各设置间的对应关系，重抽 5,000 次。方括号是按最大标准化偏差估计的 95% 同时区间。")
    print("即使同卡、同起点，独立仿真也可能出现不同结局。交叉对照描述固定模型在测试时替换参数的影响，不能据此断言改动训练中的某一项就会产生同样的效果。")


if __name__=='__main__':
    path,tag=Path(sys.argv[1]),sys.argv[2]
    display(records(path,tag),tag)
