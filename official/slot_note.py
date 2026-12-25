"""Render the held-out table only after recomputing the complete bootstrap panel and denominators."""
import json,sys
from pathlib import Path
import numpy as np
from slot_data import sha,TAGS,stamp
from slot_score import inference,ORDER,compare,COLS
from slot_verify import FIT,SOURCE
from slot_fit import choose,MIX

REVIEW='0ee52845e29bff5b04fb098c93b9d387972045d210de015cecdf8594c3655315'
CROSS='67bb9cd07c3f8e87e25c5b07ad62c1452d0cc55ff25155a06ed02ad42383184e'


def read(folder,name,digest):
    path=folder/(name+'.json')
    assert sha(path)==digest
    return json.loads(path.read_bytes())


def verify(fit,d,c):
    assert d['source']==c['source']==fit['inputs']==SOURCE and d['fit']==FIT
    assert d['q']==fit['law']['sha'] and tuple(d['columns'])==ORDER
    a=fit['law']
    pick,cost=choose(np.array(a['sums']))
    assert pick==a['combination'] and cost==a['cost'] and tuple(a['grid'])==MIX
    assert sum(i['valid'] for i in a['folds'])==fit['examples']==c['sizes'][0]
    assert all(i['train']+i['valid']==fit['examples'] for i in a['folds'])
    groups={}
    for h,tag in enumerate(TAGS[1:]):
        s=d['data'][tag]
        rows=np.array(s['totals'])
        groups[tag]=rows
        z=rows.sum(0)
        assert s['roots']==z[0]==c['sizes'][h+1] and 0<s['shared']<s['roots']
        assert 0<s['shared_slots']<=s['slots']<=s['roots']
        means=z[1:].reshape(4,3)/z[0]
        cost=means[:,:1]*means[:,1:]
        for k,name in enumerate(ORDER):
            v=s['summary'][name]
            np.testing.assert_allclose(v['cost'],cost[k],rtol=1.e-11)
            np.testing.assert_allclose(v['means'],means[k],rtol=1.e-11)
            assert all(abs(u['max_share']*u['absolute']-u['maximum'])<1.e-11*max(1.,u['maximum']) for u in v['terms'])
        diff,ok=compare(z[None])
        assert ok.all()
        for k,name in enumerate(ORDER[1:]):
            for j,t in enumerate(COLS):
                np.testing.assert_allclose(diff[0,k,j],d['stats']['rows'][tag][name][t]['value'],atol=1.e-11)
    check=inference(groups,pick==0.)
    assert check['valid'] and d['stats']['valid'] and check['improved']==d['stats']['improved']
    np.testing.assert_allclose(check['critical'],d['stats']['critical'],rtol=1.e-10)
    for h in groups:
        for k in ORDER[1:]:
            for j in COLS:
                a0,b0=(item['rows'][h][k][j] for item in (check,d['stats']))
                np.testing.assert_allclose([a0['sd'],*a0['joint']],[b0['sd'],*b0['joint']],rtol=1.e-10,atol=1.e-12)
    for k in COLS:
        r=c['axes'][k]
        np.testing.assert_allclose(sum(t['point'] for t in r['bins']),r['all']['point'],atol=1.e-11)
        assert sum(t['size'] for t in r['bins'])==fit['slots']


def interval(z):
    a,b=z['joint']
    return f"{100*z['value']:+.3f}% [{a*100:+.3f}%, {b*100:+.3f}%]"


def render(folder):
    f=read(folder,'slotFit80',FIT)
    c=read(folder,'slotCross80',CROSS)
    d=read(folder,'slotReview80',REVIEW)
    verify(f,d,c)
    v=f['law']
    def pct(x):
        return f'{100*x:+.3f}%'
    print('# 从首帧估计每个开局的抽样概率\n')
    print('**两批开发留出都支持进一步减小方差。**' if d['stats']['improved'] else '**两批开发留出未通过原判据。**')
    print(f"三折验证选出 {v['combination']:.0%} 逐槽表和 {1-v['combination']:.0%} 十档表的混合。混合后的表与十档表的总变差距离为 {v['variation']:.2%}。")
    print('以下比较均不分裂。冻结 72,000 轮策略，使用训练侧参照道，按相同仿真步数折算。负值有利于逐槽混合表。区间没有计入训练随机性或换表后条件分布的变化。\n')
    print('## 各用自己的分母\n')
    print('每项是混合表的成本除以右侧参照表成本再减一。原始梯度和固定 Adam 分母共十二项，按段对双卡批重抽 10,000 次，逐次重算分母和乘积，给 95% 同时区间。两个开发批都曾用来核对十档表。\n')
    print('|批次|参照表|原始梯度|固定 Adam 分母|局长变化|单局原始二阶矩变化|')
    print('|---|---|---:|---:|---:|---:|')
    groups=tuple(zip(TAGS[1:],('一','二')))
    names=('逐槽混合','十档','全库均匀','现行风险')
    for k,label in groups:
        data=d['data'][k]['summary']
        for key,title in zip(ORDER[1:],names[1:],strict=True):
            a=d['stats']['rows'][k][key]
            delta=np.array(data['slot']['means'])/data[key]['means']-1.
            print(f"|{label}|{title}|{interval(a['raw'])}|{interval(a['adam'])}|{pct(delta[0])}|{pct(delta[1])}|")
    print('\n两批相对十档的平均局长都缩短约半步，单局原始二阶矩有所增加。两项相乘后仍有小幅净收益。固定 Adam 分母只近似参数缩放。以上均为策略梯度，不含价值网络梯度。\n')
    print('## 样本量与最大单局贡献\n')
    for k,label in groups:
        s=d['data'][k]
        print(f"第{label}批 {s['roots']:,} 局、{s['slots']:,} 个不同槽，其中 {s['shared']:,} 局的初始槽在拟合样本中出现过，涉及 {s['shared_slots']:,} 个槽。")
    print('这里只核同一训练库的后续抽取，未验证新库泛化。下表有效样本数按抽样概率比计算，最大贡献除以该项逐局绝对值之和。\n')
    print('|批次|表|平均步数|平均概率比|有效样本数|步数最大占比|原始最大占比|固定分母最大占比|')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for k,label in groups:
        for key,title in zip(ORDER,names,strict=True):
            s=d['data'][k]['summary'][key]
            extra='|'.join(f"{z['max_share']:.4%}" for z in s['terms'])
            print(f"|{label}|{title}|{s['means'][0]:.3f}|{s['mass']:.5f}|{s['effective']:,.0f}|{extra}|")
    print('\n## 拟合、交叉乘积和局限\n')
    print('两份训练库首帧各有 294 维输入。取其均值和绝对差，再加两份风险预测，共 590 维。用建表批内部三折验证选比例，指标为三折样本合并后计算的原始成本。\n')
    print('|逐槽表混合比例|验证成本|相对纯十档|\n|---:|---:|---:|')
    for r,x in zip(v['grid'],v['cost'],strict=True):
        print(f"|{r:.0%}|{x:,.2f}|{pct(x/v['cost'][0]-1)}|")
    print(f"\n纯逐槽解有 {v['full']['bound']:,} 个槽触及均匀概率一半的下限，最终混合表每槽概率为均匀值的 {v['smallest']:.3f} 至 {v['largest']:.3f} 倍。五项任务共用一张表，不设任务配额。\n")
    print('两批留出的同槽交叉乘积检查了风险档内是否还有调整空间。该量只用于检查局部方向。重抽标准差仅描述波动。去掉极端贡献是事后敏感性检查，每档分别去掉一个槽，重算档内中心，保留原开局总分母，未改动拟合和报告用样本。\n')
    print('|尺度|两边命中槽数|配对局数|交叉乘积|重抽标准差|删去各档最大绝对贡献后|')
    print('|---|---:|---:|---:|---:|---:|')
    for k,title in zip(COLS,('原始','固定 Adam 分母'),strict=True):
        a=c['axes'][k]
        r=a['bins']
        drop=sum(t['adjusted']['signed_max']*t['size']/(t['size']-1) for t in r)
        print(f"|{title}|{sum(t['both'] for t in r):,}|{sum(t['pairs'] for t in r):,}|{a['all']['point']:.3f}|{a['all']['draw_sd']:.3f}|{a['all']['point']-drop:.3f}|")
    print('\n[方案](SLOT_PLAN_CN.md) · [原始输入核对](slotTrial80.json) · [交叉乘积](slotCross80.json) · [拟合摘要](slotFit80.json) · [批级留出](slotReview80.json) · [复算程序](slot_verify.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
