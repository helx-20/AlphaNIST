"""Report pool balancing in native PPO units and reconcile against the fixed-denominator identity."""
import sys
import json
import math
from pathlib import Path
from hashlib import sha256
from balance_stats import run, CODES


def get(root):
    formal=root/'balanceGram97formal.json'
    pilot=json.loads((root/'balanceGram97pilot.json').read_bytes())
    data=json.loads(formal.read_bytes())
    res=json.loads((root/'balanceResults97.json').read_bytes())
    assert res['source']==sha256(formal.read_bytes()).hexdigest() and res==run(formal)
    assert pilot['part']=='pilot' and len(pilot['rows'])==2
    assert data['actor']==pilot['actor']==res['actor'] and data['network']==pilot['network']
    assert data['methods']==pilot['methods']==['time','shuffle','balance']
    assert max(c['max_relative'] for a in pilot['rows'] for c in a['cards'])<.01
    assert min(c['min_cosine'] for a in pilot['rows'] for c in a['cards'])>.999
    return res,data


def verify(r,d):
    assert r['n']==len(d['rows'])==96 and r['codes']==CODES and len(r['rows'])==18
    for level in ('sweep','mini'):
        v=r['pieces'][level]
        m=r['rows']
        for i in range(3):
            assert v['between'][i]>0 and v['within'][i]>0
            assert math.isclose(v['between'][i]+v['within'][i],v['total'][i],rel_tol=1e-10)
        for a,b in [(2,0),(2,1),(1,0)]:
            key=level+'_'+CODES[a]+CODES[b]+'_'
            diff=lambda name:m[key+name]['point']
            assert abs(diff('variance')-100*(v['total'][a]/v['total'][b]-1))<1e-8
            if a==2:
                assert abs(diff('variance')+diff('bias2')-diff('mse'))<1e-8
            if (a,b)==(2,1):
                assert abs(diff('within')+diff('between')-diff('variance'))<1e-8
                assert (diff('mse') < -50)==(v['observed_within_cut_pct']>v['required_within_cut_pct'])
        assert r['passed'][level]==all(m[level+'_B'+k+'_'+q]['hi']< -50 for k in 'CR' for q in ('variance','mse'))
    for x in r['rows'].values():
        assert x['se']>0 and x['lo']<=x['point']<=x['hi']
        for end,sign in [('lo',-1),('hi',1)]:
            assert math.isclose(x[end],x['point']+sign*x['se']*r['critical'],abs_tol=1e-8)


def render(r,d):
    verify(r,d)
    print('# 在四倍候选数据中平衡训练批\n')
    ci=lambda k:'{point:+.3f}% [{lo:+.3f}, {hi:+.3f}]'.format(**r['rows'][k])
    words=lambda k:('通过' if r['passed'][k] else '未通过')
    print(f'**整段{words("sweep")}方差及计偏移误差均下降一半的检验，首小批{words("mini")}同一检验。** '
          '本次冻结 84,000 轮策略。每池生成四倍自然数据，从四组中等概率取一组时，单次进入训练的数据量保持不变。'
          '为测量这种抽法，四个组都在同一个策略上反传，未执行优化器更新。不能据此推断续训成功率或每小时的收益。\n')
    print('C 按原时间顺序，R 打乱整条 32 步片段后均分，B 按梯度投影及归一化所需统计量平衡分组。'
          '首小批指单次打乱后第一份数据，整段取四个小批梯度的平均。下表均以右侧方法的总方差为分母，负数代表降低。'
          '均值偏移平方用异池乘积估计，估计值允许为负。\n')
    print('| 范围 | 对照 | 方差变化 | 均值偏移平方占比 | 含偏移的均方误差变化 |')
    print('|---|---|---:|---:|---:|')
    levels={'sweep':'整段','mini':'首小批'}
    for k,label in levels.items():
        for pair in ('BC','BR','RC'):
            p=k+'_'+pair+'_'
            fields=[ci(p+'variance')]+([ci(p+'bias2'),ci(p+'mse')] if pair[0]=='B' else ['—','—'])
            print(f'| {label} | {pair[0]} 对 {pair[1]} | '+' | '.join(fields)+' |')
    print('\n## 方差来自哪里\n')
    print('| 范围 | 方法 | 池间方差 | 池内方差 | 总方差 |')
    print('|---|---|---:|---:|---:|')
    for k,label in levels.items():
        a=r['pieces'][k]
        for i,c in enumerate(CODES):
            print(f'| {label} | {c} | {a["between"][i]:.7g} | {a["within"][i]:.7g} | {a["total"][i]:.7g} |')
    print('\n对 R 的总方差归一后，以下两列相加等于 B 对 R 的方差变化。最后两列改用 R 的池内方差作分母，'
          '按实测池间项和偏移项反算均方误差减半所需的池内降幅，仅作点估计。\n')
    print('| 范围 | 池间变化 | 池内变化 | 所需池内降幅 | 实际池内降幅 |')
    print('|---|---:|---:|---:|---:|')
    for k,label in levels.items():
        a=r['pieces'][k]
        print(f'| {label} | {ci(k+"_BR_between")} | {ci(k+"_BR_within")} | '
              f'{a["required_within_cut_pct"]:.2f}% | {a["observed_within_cut_pct"]:.2f}% |')
    v=d['rows']
    assert len(v)==96 and all(len(x['cards'])==2 for x in v)
    err=max(q['fixed_error'] for x in v for q in x['detail'])
    gap=max(max(q['projection']['gap']) for x in v for q in x['cards'])
    fixed=[sum(x['detail'][i]['fixed_within'] for x in v) for i in range(3)]
    sketch=[sum(q['scores'][m][0] for x in v for q in x['cards']) for m in d['methods']]
    print('\n## 分组目标与真实训练梯度\n')
    print(f'相比随机分组，逐卡求和的投影列组间残差平方变化 {sketch[2]/sketch[1]-1:+.2%}，'
          f'两卡合并、共同分母下的整段池内方差变化 {fixed[2]/fixed[1]-1:+.2%}。'
          '前者是分组时优化的指标，后者用全部参数直接反传。主表再计入按各自样本重算标准化和权重分母的影响。'
          f'投影求和最大相对误差 {gap:.3g}，固定分母时四组均值与原顺序之差除以原四组梯度的均方根，最大值 {err:.3g}。')
    print(f'\n96 个独立双卡池分别留一，用 10,000 组共享高斯乘子同时覆盖 18 项，95% 临界倍数 {r["critical"]:.6f}。'
          '对 C 和 R 的两项方差、两项含偏移误差区间上端都小于 −50% 才通过。'
          '区间只反映固定模型下重采数据的波动。')
    print('\n[事先方案](BALANCE_POOL_CN.md) · [短测](balanceGram97pilot.json) · '
          '[正式池汇总](balanceGram97formal.json) · [区间与判据](balanceResults97.json)')


if __name__=='__main__':
    render(*get(Path(sys.argv[1])))
