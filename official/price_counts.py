"""Report realized lane accounting, start counts and a conservative paired-label diagnostic."""
import json
from pathlib import Path
from renew_binary import finish
from renew_traffic import TASKS
from renew_gate import CAP
NAMES={'plain':'不分裂','head':'学习打分','price':'净收益排序'}


def compare(x,y):
    """Control data are identical apart from summation order of floating-point terms."""
    assert type(x) is type(y)
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            compare(x[k],y[k])
    elif isinstance(x,list):
        for a,b in zip(x,y,strict=True):
            compare(a,b)
    elif isinstance(x,float):
        from math import isclose,isfinite
        assert isfinite(x) and isfinite(y) and isclose(x,y,rel_tol=2.e-11,abs_tol=1.e-13),(x,y)
    else:
        assert x==y,(x,y)


def load(root,name):
    return json.loads((root/(name+'.json')).read_bytes())


def check(root,n):
    assert n in (36,4000)
    gate=load(root,f'renewGate{n}')
    paths=load(root,f'priceTraffic{n}')
    binary=load(root,f'priceBinary{n}')
    assert gate['updates']==binary['updates']==paths['updates']==n
    assert paths['complete_margin']==318 and binary['margin']==350
    assert paths['tasks']==binary['tasks']==TASKS
    ref=load(root,f'renewFailures{n}')
    labels=load(root,f'renewBinary{n}')
    if n==4000:
        times=load(root,'priceTime76')
        compare({k:times[k] for k in ('plain','head')},{k:v for k,v in load(root,'renewTime76').items() if k!='duration'})
    out={}
    for m in NAMES:
        p,b=paths['groups'][m],binary['groups'][m]
        assert p['receipt']==b['proof']
        if m!='price':
            compare(p,ref['groups'][m])
            compare(b,labels['groups'][m])
        if n==4000:
            assert p['receipt']==times[m]['proof']
        t=p['total']
        for k,v in t.items():
            if isinstance(v,int):
                assert v==sum(x[k] for x in p['by_task'])
        assert t['total_steps']==n*32*8192
        assert t['raw']==t['roots']+t['extra'] and t['extra']==t['twice_failed']
        assert t['roots']==sum(t[k] for k in ('no_split_failed','parent_failed','child_failed','twice_failed','split_open_failed'))
        assert t['acted']==sum(t[k] for k in ('no_split_open','no_split_failed','no_split_success','selected'))
        assert t['early']==sum(t[k] for k in ('source_only','copy_only','both_failed','neither'))
        assert b['all']['roots']<=t['acted'] and b['all']['raw']<=t['raw']
        assert b['all']['split']<=t['selected']
        compare(finish({k:sum(x[k] for x in b['tasks']) for k in b['tasks'][0]}),b['all'])
        if m!='plain':
            g=gate['groups'][m]
            assert g['inputs']==p['receipt']
            z=g['total']
            assert z['checks']==2*((32*n-1)//8) and z['nominal']==z['checks']*CAP
            assert z['chosen']==t['selected']==t['replaced']
            assert z['steps']==t['steps'] and z['cross_steps']==t['cross_steps']
            assert z['unrestricted']==z['chosen']+z['vetoes']
            assert z['nominal']==z['unrestricted']+z['limited_by_space']+z['limited_by_age_or_history']
            for k in g['windows'][0]:
                assert z[k]==sum(s[k] for s in g['windows'])
        else:
            assert t['selected']==t['steps']==t['extra']==0
        out[m]=(t,p['by_task'],b['all'])
    return out,gate['groups']


def counts(root,n=4000):
    items,gates=check(root,n)
    print('\n## 同样仿真步数下，分裂实际占了多少资源\n')
    print('只统计实际执行过动作的开局。副本占用刚重置的道，这条道未执行的开局不计。失败开局按原始开局去重，同一初态再次独立抽到属于新开局。')
    print('\n| 方法 | 开局 | 失败路径 | 失败开局 | 比不分裂增减 | 两路都失败 | 安全失败路径 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for m,(t,rows,b) in items.items():
        delta=t['roots']-items['plain'][0]['roots']
        print(f"| {NAMES[m]} | {t['acted']:,} | {t['raw']:,} | {t['roots']:,} | {delta:+,} | {t['extra']:,} | {t['safety']:,} |")
    print('\n失败开局等于失败路径减去两路都失败的开局。训练结束前只有一路失败、另一路未结束的，已经计为一个失败开局。')
    print('\n| 方法 | 候选和空道允许的份数 | 分数门槛少选 | 实际副本 | 每份已用步数 | 副本占全部步数 | 跨过采样段末的步数占副本 | 未走完 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for m in ('head','price'):
        z=gates[m]['total']
        t=items[m][0]
        print(f"| {NAMES[m]} | {z['unrestricted']:,} | {z['vetoes']:,} | {t['selected']:,} | {t['steps']/t['selected']:.2f} | {t['steps']/t['total_steps']:.3%} | {t['cross_steps']/t['steps']:.2%} | {t['censored']:,} |")
    z=gates['price']['total']
    print(f"\n净收益排序共检查 {z['checks']:,} 次。每次最多 20 份，按年龄和此前是否已分裂排除后少 {z['limited_by_age_or_history']:,} 份，按刚重置道数再少 {z['limited_by_space']:,} 份。按正分门槛还少 {z['vetoes']:,} 份，涉及 {z['veto_active']:,} 次检查。每份已用步数含训练末尾未走完的副本。")
    print('\n## 选到哪些任务，在哪些任务上增加失败路径\n')
    print('| 方法 | 任务 | 副本 | 副本步数 | 未分裂开局失败 | 仅原道失败 | 仅副本失败 | 双失败 | 有失败但未走完 | 失败开局相对不分裂 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m in ('head','price'):
        for i,r in enumerate(items[m][1]):
            delta=r['roots']-items['plain'][1][i]['roots']
            keys=('selected','steps','no_split_failed','parent_failed','child_failed','twice_failed','split_open_failed')
            print(f"| {NAMES[m]} | {TASKS[i]} | "+' | '.join(f'{r[k]:,}' for k in keys)+f' | {delta:+,} |')
    print('\n仅原道、仅副本和双失败三列只统计两路都走完的开局。两条训练的状态分布会随更新分化，不能把逐任务差值当作删掉副本后的反事实。')
    print('\n## 两路的失败标签是否提供了额外信息\n')
    print('按原始开局时刻给足 350 步。设两条失败标记为 A、B，开局权重为 w。配对平均相对随机保留一路，少掉的二阶矩贡献为 w²(A−B)²/4。两路都失败时该项为零。这里估计的是二值失败率，策略梯度还取决于动作和优势。')
    print('\n| 方法 | 有完整观察期的开局 | 其中分裂 | 一成一败 | 方差节省比例 | 抵消额外成本所需 | 计入步数的变化 | 按权重和归一化后的变化 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for m in ('head','price'):
        b=items[m][2]
        print(f"| {NAMES[m]} | {b['roots']:,} | {b['split']:,} | {b['opposite']:,} | {b['plain']['saved']:.3%} | {b['min_saved']:.3%} | {b['plain']['cost_adjusted']:+.3%} | {b['normalized']['cost_adjusted']:+.3%} |")
    print('\n成本按保留一路的平均用步与多走一路的平均用步拆分。最后两列小于零表示这批开局中，方差下降足以抵消额外步数。仅作独立开局近似下的描述，训练中策略不断变化，无法由此推出成功率或梯度的变化。')
    print(f'\n[实际占用](priceTraffic{n}.json) · [名额](renewGate{n}.json) · [二值统计](priceBinary{n}.json) · [复算](price_measures.py)')


if __name__=='__main__':
    import sys
    counts(Path(sys.argv[1]),int(sys.argv[2]))
