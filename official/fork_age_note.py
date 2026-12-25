"""Render the declared fork-age replay and validate all saved inferential numbers."""
import json,sys
from pathlib import Path
import numpy as np
from fork_age_source import PRICE,SOURCES,CACHE,sha
from fork_age_stats import PINS,PAIR,report,evaluate

PIN='c1adfc1aa4ba5990aef5a26946ddf0ef26794c3f5e4e2cdcaffc9fe55aa4c721'
GROUPS=['合并','8–31','32–63','64–128']
SCOPE=['两份并集','四份并集']
NAMES=['局龄减原始','局龄减合并','合并减原始']


def close(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for k in a:
            close(a[k],b[k])
    elif isinstance(a,(float,list)):
        np.testing.assert_allclose(a,b,rtol=2.e-12,atol=1.e-13)
    else:
        assert a==b


def intervals(r):
    lo=r['joint']
    pt=r['value']*100
    if not lo:
        return f'{pt:+.4f}%（退化）'
    return f'{pt:+.4f}% [{100*lo[0]:+.4f}%, {100*lo[1]:+.4f}%]'


def check(x):
    assert x['price']==PRICE and x['private_source']==CACHE and x['cut']==[32,64]
    assert x['source']=={str(t):s for t,(f,s) in SOURCES.items()} and x['caches']==PINS
    ep=x['endpoints']
    close(x['stats'],report(ep))
    assert x['stats']['family']==x['stats']['defined']==24 and x['stats']['draws']==10000
    for t,v in ep.items():
        a=np.array(v['measure'])
        assert a.shape==(192,23) and np.isfinite(a).all()
        assert a[:,0].sum()==v['ref'] and a[:,4].sum()==v['birth']
        np.testing.assert_array_equal(a[:,5:8],a[:,14:17])
        close(v['whole'],evaluate(a.sum(0,keepdims=True))[0][0])
        assert len(set(v['count']))==1 and v['empty']==v['short']==0
        for j,(l,r) in enumerate(PAIR):
            st,earlier,later,li,ri=v['moves'][j]
            assert st+earlier+later+li==v['count'][l] and st+earlier+later+ri==v['count'][r]
        table=np.array(v['study']['coeff'])
        close(table[0,:5].tolist(),table[1:,:5].sum(0))
        close(table[:,-2:].tolist(),table[:,[1,3]]/table[:,[2,4]])
        assert np.sum(np.array(v['bins'])[:,:,0])==v['n_edge'] and min(v['q'])>0
        assert not x['stats']['results'][t]['passed']
    assert np.sum(np.array(x['random'])[:,:,0])==12288


def bins(table):
    a=np.array(table)
    assert a.shape==(5,3,7)
    assert (a[:,:,0]>=0).all()
    np.testing.assert_allclose(a[:,:,3]-a[:,:,1]-PRICE*(a[:,:,4]-a[:,:,2]),a[:,:,5],rtol=1.e-9,atol=1.e-6)
    print('| 原净分档 | 8–31 步 | 32–63 步 | 64–128 步 |')
    print('|---|---:|---:|---:|')
    for j,b in enumerate(a):
        if b[:,0].sum()==0:
            continue
        label='非正' if j==0 else f'正分 {j}'
        nums=[f'{int(n):,} / {r/n:+,.0f}' if n else '—' for n,h,d,g,l,r,u in b]
        print('| '+label+' | '+' | '.join(nums)+' |')


def render(x):
    check(x)
    ep=x['endpoints']
    print('# 按局龄校正分裂得分，能否把名额给更合算的开局')
    print()
    print('**暂不改排序。** 第 72、80 千轮，按局龄校正都改变了许多开局的入选情况和分裂时点，但和原始打分、合并校正相比，原始梯度的区间都跨零。第 72 千轮固定 Adam 分母后，两项主比较反而变差。两端都未通过[事先写下的条件](FORK_AGE_CN.md)。')
    print()
    print('这里固定策略、原有风险开局表和仿真总步数。每个检查点分别用前 96 个双卡批拟合，再用后 192 批验证。只在分裂前已有提名且真实跑过两路的状态中重选。主范围是旧头第 32 步起与新头第 8 步起两份提名的并集。四份并集当作敏感性检查，其余两份提名的规则随检查点变化。')
    print()
    print('## 方差变化')
    print()
    print('各项是两种选择的成本乘方差之差，除以同检查点同表不分裂的成本乘方差。负数较好。')
    print()
    print('| 千轮 | 范围 | 比较 | 原始梯度 | 固定 Adam 分母 |')
    print('|---:|---|---|---:|---:|')
    for t,r in x['stats']['results'].items():
        for j,(tag,line) in enumerate(r['rows'].items()):
            print(f"| {t} | {SCOPE[j//3]} | {NAMES[j%3]} | {intervals(line['raw'])} | {intervals(line['adam'])} |")
    print()
    print(f"两端分别在两个留出段内有放回抽取双卡批。10,000 次联合重抽，24 项同时 95% 区间，临界倍数 {x['stats']['critical']:.6f}。固定拟合所得系数，不含重拟合、重训或换策略的波动。")
    print()
    print('下表比较两份并集上，各规则相对不分裂能降低多少原始梯度方差。')
    print()
    print('| 千轮 | 参照开局 | 候选开局 | 原始打分 | 合并校正 | 局龄校正 |')
    print('|---:|---:|---:|---:|---:|---:|')
    for t,r in ep.items():
        g=[f"{-100*row[0]:.3f}%" for row in r['whole'][:3]]
        print(f"| {t} | {r['ref']:,} | {r['birth']:,} | "+' | '.join(g)+' |')
    print()
    print('## 谁被换了')
    print()
    print('按每次检查时仍空着的环境数确定名额，最多 16 份。从预跑开始，六套回放分别记住已经分过的原开局。每卡每次检查都复现了原始名单。下表只算正式八次，共 3,072 个卡上时刻。每个检查点的留出段均未遇到零名额或正分不足。左边提前、推迟都指同一个原开局。')
    print()
    print('| 千轮 | 范围 | 比较 | 同开局同时 | 左边提前 | 左边推迟 | 仅左 | 仅右 |')
    print('|---:|---|---|---:|---:|---:|---:|---:|')
    for t,r in ep.items():
        for j,line in enumerate(r['moves']):
            print(f'| {t} | {SCOPE[j//3]} | {NAMES[j%3]} | '+' | '.join(f'{z:,}' for z in line)+' |')
    print()
    print('## 较晚的开局为什么会被提到前面')
    print()
    print('每一档都用原打分入选记录的总量比校正，节省项已含开局权重平方。按校正后的节省减去校正后的预计余步乘 89.64052 排序。')
    print()
    print('| 千轮 | 局龄 | 拟合份数 | 实测节省 / 预计节省 | 实测步数 / 预计步数 |')
    print('|---:|---|---:|---:|---:|')
    for t,r in ep.items():
        for label,(n,g,h,l,d,a,b) in zip(GROUPS,r['study']['coeff'],strict=True):
            print(f'| {t} | {label} | {n:,} | {a:.4f} | {b:.4f} |')
    print()
    print('### 原名单后半名次')
    print()
    print('每格为份数 / 平均净分残差，正值表示低估。残差为实际节省减预计节省，再减去实际与预计余步差乘 89.64052。净分档从低往高排，分界只取拟合段。整数名额为 k 时从第 ⌊k/2⌋+1 名算起，观察不到未获提名的落选者。')
    for t,r in ep.items():
        print()
        bounds='、'.join(f'{v:.1f}' for v in r['study']['bounds'])
        q='、'.join(f'{v:.1f}' for v in r['q'])
        print(f"**{t} 千轮**共 {r['n_edge']:,} 份，分界 {bounds}。末位入选净分的最小值、下四分位数、中位数、上四分位数和最大值分别为 {q}。")
        print()
        bins(r['bins'])
    print()
    print('### 72 千轮独立随机名单')
    print()
    print('另取未参加拟合的 12,288 对，用仅见过训练批的部分拟合头及 72 千轮的分界。各检查时刻单独抽样，和上表使用的完整头、混龄竞争名单有区别。')
    print()
    bins(x['random'])
    print()
    n=int(np.array(x['random'])[2:,:,0].sum())
    print(f'正分第 2–4 档合起来仅 {n} 份。原名单后半名次里，早期常被高估、较晚常被低估。不能据此推断未入选的较晚开局也有同样的偏差。局龄校正给更多较晚的开局机会，也会放弃其他开局，决策以整份名单的成本与节省为准。')
    print()
    print('[分段总量、残差与配对区间](forkAge76.json) · [原件核对](fork_age_source.py) · [回放](fork_age_rank.py) · [统计](fork_age_stats.py) · [测试](test_fork_age.py)')


if __name__=='__main__':
    fp=Path(sys.argv[1])/'forkAge76.json'
    assert sha(fp)==PIN
    render(json.loads(fp.read_bytes()))
