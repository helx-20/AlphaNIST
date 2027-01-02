"""Matched success estimates for a predeclared entropy-coefficient comparison."""
import json,hashlib,sys
from pathlib import Path
from bridge_note import row,table,ARMS,ENDPOINTS,N,sign,rate,check

CODES=('new','high')
OPEN=tuple(ARMS)
LOW=('fnhd','fcjd','ffjd')
ZERO=('fnhz','fcjz','ffjz')
LABEL={v:ARMS[OPEN[i]] for group in (OPEN,LOW,ZERO) for i,v in enumerate(group)}
BETA={v:k for g,k in ((OPEN,'0.006'),(LOW,'0.0024'),(ZERO,'0')) for v in g}


def display(z,family,k):
    p=z[family]['items'][k]
    n=z['paired'][k]['net']
    assert abs(p['pp']*1024-n)<1.e-6
    if p['joint'] is None:return sign(n)+' [不可估]'
    lo,hi=p['joint']
    return f'{n:+,d} [{lo*1024:+.1f}, {hi*1024:+.1f}]'


def points(z,folder):
    x={}
    ref=None
    for a in z['ages']:
        for v in OPEN+LOW+(ZERO if a==114 else ()):
            f=folder/f'bridge{v}{a}.json'
            assert hashlib.sha256(f.read_bytes()).hexdigest()==z['files'][f.name]
            d=json.loads(f.read_bytes())
            check(d,v,a)
            if ref is None:ref=d
            assert all(d[k]==ref[k] for k in ('grid','risk','old'))
            assert d['records']['test']['old']==ref['records']['test']['old']
            assert d['test']['groups']['old']['counts'][0]==N-z['old_fail']
            x[a,v]=d
    assert len(x)==len(z['files'])
    return x


def show(z,x):
    ages=z['ages']
    early=ages==[114]
    assert early or ages==[114,115,117,119,120]
    last=ages[-1]
    assert z['trials']==N and z['draws']==5000 and z['seed']==144313
    n,m=(18,26) if early else (42,84)
    assert len(z['primary']['items'])==z['primary']['family']==n
    assert len(z['secondary']['items'])==z['secondary']['family']==m
    total=lambda a,v,c:x[a,v]['test']['groups'][c]['counts'][0]
    best=max((total(a,v,c),a,v,c) for a,v in x if a==last for c in CODES)
    b=best[0]
    bestname='、'.join(f'{LABEL[v]}组（熵系数 {BETA[v]}，{ENDPOINTS[c]}）' for a,v in x if a==last for c in CODES if total(a,v,c)==b)
    old=N-z['old_fail']
    stages='前 1,000 轮' if early else '到 12 万轮'
    print(f'# 四成噪声续训{stages}，降低熵系数有帮助吗？\n')
    print(f'在 {last},000 轮，{bestname}最高，成功率 **{rate(b)}**，失败 {N-b} 局。'
          f'起点 113,000 轮同卡重测 {rate(old)}，失败 {N-old} 局。相对起点净成功差 {sign(b-old)} 局。')
    if N-b<=102:print('该点在这五库达到 99.9%。')
    else:print(f'要达到 99.9%，该点还需净减少 {N-b-102} 次失败。')
    for c in CODES:
        improvement=[total(last,v,c)-total(last,w,c) for v,w in zip(LOW,OPEN,strict=True)]
        print(f'\n{ENDPOINTS[c]}时，0.0024 相比 0.006 在只用二范数、加初态重采样、再加分裂三组的净成功差依次为 '+
              '、'.join(sign(i) for i in improvement)+' 局。')
    print('\n各组均从同一份模型和优化器状态继续训练，动作标准差乘 0.4，模型内部标准差可学。每个小批前按梯度二范数有放回抽样并补权。关熵只比较前 1,000 轮。每种设置独立在开发库选定接管阈值，五库测试同卡逐局配对。路由比较包含了模型和选定阈值两者的作用。')
    print('\n## 同一训练方法换熵系数，净多成功多少局？\n')
    if early:print('这是 114,000 轮的早期观察。长训完成后将按全部 42 项重新给区间。\n')
    print(f'每种设置测 102,400 局。表中是前一系数减后一系数的净成功局数和 95% 同时区间。主表共 {n} 项。正数表示前者成功更多。\n')
    table('千轮','训练方法','熵系数之差','单模型','按步路由')
    keys=set()
    for a in ages:
        for i,o in enumerate(OPEN):
            pairs=[(LOW[i],o)]
            if a==114:pairs.extend([(ZERO[i],o),(LOW[i],ZERO[i])])
            for v,w in pairs:
                cols=[]
                for c in CODES:
                    k=f'{a}_{v}_{w}_{c}'
                    keys.add(k)
                    assert total(a,v,c)-total(a,w,c)==z['paired'][k]['net']
                    cols.append(display(z,'primary',k))
                row(a,LABEL[v],BETA[v]+' 减 '+BETA[w],*cols)
    assert keys==set(z['primary']['items'])
    signs=[z['primary']['items'][k]['direction'] for k in keys]
    print(f"\n有 {signs.count('positive')} 项区间全正，{signs.count('negative')} 项全负，{signs.count('unresolved')} 项包含零，{signs.count('undefined')} 项无法估计。")
    print('\n## 五库成功率与接管前后的得失\n')
    print(f'起点同卡重测成功 {old:,} 局。最后两列是在同一续训模型下，路由相对全程续训模型的变化。单次成败变化也可能包含重跑仿真时的波动。\n')
    table('千轮','训练方法','熵系数','单模型','按步路由','接管局数','挽回','新增失败')
    for (a,v),d in x.items():
        r=d['test']['paired']['high_new']
        row(a,LABEL[v],BETA[v],*(rate(total(a,v,c)) for c in CODES),d['reach']['test']['route_used'],r['saved'],r['lost'])
    print('\n## 如果开局只能二选一，还差多少？\n')
    print(f'这里单独比较全程起点模型与全程续训模型。五库 {N:,} 局最多失败 {N//1000} 局才能达到 99.9%，相对起点至少要净挽回 {N-old-N//1000} 局。假如每局结束后可以从两次记录里挑成功的那次，两边都失败的局仍然无法挽回。末列假定能保留所有挽回，计算最多还可以丢掉多少原先的成功。若两边共同失败已经超标，直接给出超出多少局。\n')
    table('千轮','方法','熵系数','续训挽回','续训丢失','两边都失败','事后择优成功率','可丢失上限')
    for (a,v),d in x.items():
        if a not in (114,120):continue
        r=d['test']['paired']['new_old']
        saved,lost=r['saved'],r['lost']
        both=N-old-saved
        e=r['matrix']
        assert len(e)==3 and all(len(k)==3 for k in e)
        assert sum(map(sum,e))==N and sum(e[0])==old and sum(k[0] for k in e)==total(a,v,'new')
        assert both==sum(sum(k[1:]) for k in e[1:]) and e[0][0]+lost==old
        assert r['net']==saved-lost==total(a,v,'new')-old
        room=N//1000-both
        row(a,LABEL[v],BETA[v],saved,lost,both,rate(N-both),str(room) if room>=0 else f'已超 {-room} 局')
    print('\n这只是两份整局记录上的事后上限，不能当作可部署的成功率。开局无法预知结局，且重跑本身有波动。按步切换可能产生另一条轨迹，因此不受这张表的上限约束。')
    print('\n## 新增设置相对起点的同槽差\n')
    print(f'以下各表组成另一个 {m} 项比较组。区间只在组内同时覆盖。\n')
    table('千轮','训练方法','熵系数','单模型减起点','路由减起点','路由减单模型')
    keys=set()
    def supp(k,delta):
        assert k not in keys and z['paired'][k]['net']==delta
        keys.add(k)
        return display(z,'secondary',k)
    for a,v in x:
        if v in OPEN:continue
        k=f'{a}_{v}_'
        row(a,LABEL[v],BETA[v],*(supp(k+c+'_old',total(a,v,c)-old) for c in CODES),
            supp(k+'high_new',total(a,v,'high')-total(a,v,'new')))
    print('\n## 同一熵系数下，再加一种采样方法有多少用？\n')
    table('千轮','熵系数','新增方法','单模型','按步路由')
    for a in ages:
        for vs in ([LOW,ZERO] if a==114 else [LOW]):
            for v,w in zip(vs[1:],vs):
                row(a,BETA[v],LABEL[v],*(supp(f'{a}_{v}_{w}_{c}',total(a,v,c)-total(a,w,c)) for c in CODES))
    if not early:
        print('\n## 0.0024 组继续训练的变化\n')
        table('120,000 减 115,000 轮','单模型','按步路由')
        for v in LOW:
            row(LABEL[v],*(supp(f'change_{v}_{c}',total(120,v,c)-total(115,v,c)) for c in CODES))
    assert keys==set(z['secondary']['items'])
    print('\n## 这些区间覆盖什么？\n')
    print('按库和任务分层，对 37,530 个初态有放回抽取 5,000 次，保留同槽的重复试次、各模型和各轮次间的对应关系。用组内最大标准化偏差的 95% 分位数构造区间。区间只反映这些评测初态的抽样波动，未覆盖不同训练种子、开发库阈值选择和事后选最高点的不确定性。两卡使用相同的种子编号，但部分对照在第一次采动作前的 GPU 随机状态已不同。结果比较各自实际训练路径，不能将差额全部归因于熵系数。')


if __name__=='__main__':
    folder=Path(sys.argv[1])
    t=json.loads((folder/('beta144_'+sys.argv[2]+'.json')).read_bytes())
    show(t,points(t,folder))
