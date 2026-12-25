"""Verify all aggregate identities before writing the tables in the registered order."""
import json
from pathlib import Path
import sys
import numpy as np
from shuffle_audit import PIN,CODE,POLICY,LAW,NETS,RISK,CENTER,FIT,summary,check_hash
from shuffle_moment import world,group_variance,momentum
from shuffle_stats import ARMS,PAIRS,METRICS,REPS,SEED


NAME={'control':'不分裂','head':'收益除以时长','price':'收益减去成本'}
LABEL=('整批梯度均方误差','第一份梯度均方误差','分组方差，含熵','分组方差，去熵',
       '二十步位移均方误差','位移的条件方差','位移条件均值的批间方差')


def near(a,b):
    np.testing.assert_allclose(a,b,atol=1.e-14,rtol=1.e-10)


def proof(root,mode):
    x=json.loads((root/f'shuffle76{mode}.json').read_bytes())
    pilot=mode=='pilot'
    assert x['mode']==mode and x['source']==PIN and x['version']==CODE
    assert [x[k] for k in ('actor','law','nets','risk','center','fit')]==[POLICY,LAW,NETS,RISK,CENTER,FIT]
    assert x['parts']==(['pilot'] if pilot else ['first','second'])
    assert len(x['cards'])==len(x['parts']) and all(v in (0,2,4,6) for v in x['cards'])
    ids=list(range(14910,14912)) if pilot else list(range(14000,14128))
    assert x['repetitions']==len(ids)
    seen=set()
    orders={}
    checks=[]
    for m in ARMS:
        raw=x['files'][m]
        assert [v['index'] for v in raw]==ids
        assert summary(raw)==x['traffic'][m]
        for i,r in zip(ids,raw,strict=True):
            assert [v['rank'] for v in r['workers']]==[0,1]
            assert len(r['rates'])==2 and all(len(a)==20 and min(a)>1.e-6 and max(a)<.011 for a in r['rates'])
            assert r['within']>0. and len(r['vector'])==3
            hashes=[r['sha'],*r['vector']]
            for j,v in enumerate(r['workers']):
                hashes.extend([v['meta'],v['panel']])
                assert orders.setdefault((i,j),v['orders'])==v['orders']
                if pilot:
                    checks.append(v)
                    assert v['repeat']['rates'] and 0<=v['repeat']['relative']<1.e-4
                    assert 0<=v['oracle']<1.e-4 and 0<=v['row']['error']<5.e-4
                else:
                    assert v['repeat'] is None and v['oracle'] is None
                row=v['row']
                assert row['gap']==0.
                near(row['conditional'],[group_variance(131072,a,b) for a,b in zip(row['sum2'],row['full2'],strict=True)])
            # Empty control panels are intentional and can have identical hashes.
            for h in hashes:
                check_hash(h)
            assert r['sha'] not in seen
            seen.add(r['sha'])
            near(r['group'],[world([v['row']['conditional'][k] for v in r['workers']]) for k in (0,1)])
    assert len({check_hash(h) for a in orders.values() for h in a})==4*len(ids)
    if pilot:
        assert x['pilot']==dict(equal=all(w['repeat']['identical'] for w in checks),
                          max_repeat=max(w['repeat']['relative'] for w in checks),
                          max_oracle=max(w['oracle'] for w in checks),max_row=max(w['row']['error'] for w in checks))
    else:
        validate(x)
    return x


def validate(x):
    r=x['study']
    assert [r[k] for k in ('strata','size','seed','reps')]==[2,64,SEED,REPS]
    assert r['coefficients']==momentum()
    d=r['details']
    for m in ARMS:
        near(d['full'][m],d['full_variance'][m]+d['full_shift'][m])
        near(d['first'][m],d['full'][m]+d['group'][m])
        near(d['motion'][m],d['total'][m]+d['motion_shift'][m])
        near(d['total'][m],d['between'][m]+d['within'][m])
        near(d['mean_variance'][m],d['between'][m]+.5*d['within'][m])
        near(np.mean([[*v['group'],v['within']] for v in x['files'][m]],0),
             [d[k][m] for k in ('group','group_policy','within')])
    for k in ('full_shift','motion_shift'):
        assert d[k]['control']==0.
    if not r['valid']:
        assert not r['passes'] and not r['estimates'] and r['critical'] is None
        return
    assert r['critical']>0. and r['valid_draws']==REPS and set(r['estimates'])==set(METRICS)
    winners=[]
    for k in METRICS:
        ref=d['total' if k in ('within','between') else k]['control']
        assert ref>0. and len(r['estimates'][k])==3
        for i,j in PAIRS:
            a,b=ARMS[i],ARMS[j]
            v=r['estimates'][k][a+'_'+b]
            delta=(d[k][a]-d[k][b])/ref
            near(v['value'],delta)
            assert v['sd']>0.
            half=r['critical']*v['sd']
            near(v['joint'],[delta-half,delta+half])
            if k=='full' and not j and delta+half<0.:
                winners.append(a)
    assert winners==r['passes']


def render(x,p):
    print('# 同一批轨迹换一种分组，分裂对策略更新还有多大影响\n')
    r=x['study']
    if not r['valid']:
        print('分母或重抽结果退化，本次不判断方向。')
    elif r['passes']:
        print('相对不分裂，整批梯度均方误差的同时区间上端小于零的规则为'+
              '、'.join(NAME[m] for m in r['passes'])+'。这只说明冻结策略时该指标下降。')
    else:
        print('两种分裂规则都未检出整批梯度均方误差下降。这个检验对千分之几的变化分辨力有限，不能据此排除小幅改善。')
    print('\n从同一份 72,000 轮不分裂模型出发，固定开局表、模型和优化器状态。两种分裂规则都用原版打分器，局龄 32 至 128 步，每 8 步每卡最多分 20 份。这一结论不直接适用于[第 8 步就开始检查的新版](SPRINT_RESULT_CN.md)。每种规则采 128 个双卡批次，每批每卡预跑 352 步后统计 4,096 道的 32 步。每批用两种独立排列各重放二十次优化，再恢复全部参数。结果衡量给定策略下的波动，不能推断续训后的成功率。')
    if r['valid']:
        print('\n## 三组配对比较\n')
        print(f"数值为差值除以不分裂组对应指标的百分比，负值表示更小。位移的两项方差统一除以不分裂组单次位移的总方差。每段 64 批，按段内的双卡批次配对重抽 10,000 次。方括号为全部 21 项的同时 95% 区间，临界倍数为 {r['critical']:.4f}。")
        print('\n| 指标 | 比值减不分裂 | 净收益减不分裂 | 净收益减比值 |\n|---|---:|---:|---:|')
        for k,title in zip(METRICS,LABEL,strict=True):
            a=[]
            for i,j in PAIRS:
                z=r['estimates'][k][ARMS[i]+'_'+ARMS[j]]
                a.append('{:+.3f}% [{:+.3f}, {:+.3f}]'.format(*(100*v for v in (z['value'],*z['joint']))))
            print('| '+title+' | '+' | '.join(a)+' |')
    print('\n## 误差的来源\n')
    print('整批梯度、首次小批梯度及单次位移均包含熵项。整批和位移的偏移平方均相对同一段内不分裂组的期望向量，按不同批次的配对差交叉内积估计，负数照录。位移的条件方差来自同一轨迹批的两次独立排列，条件均值的批间方差已扣掉两次排列的残余波动。')
    d=r['details']
    print('\n| 规则 | 整批方差 | 偏移平方 | 整批误差 | 分组方差 | 首份误差 |\n|---|---:|---:|---:|---:|')
    def table(keys):
        for m in ARMS:
            print('| '+NAME[m]+' | '+' | '.join(f'{d[k][m]:.7g}' for k in keys)+' |')
    table(['full_variance','full_shift','full','group','first'])
    print('\n| 规则 | 位移条件方差 | 条件均值的批间方差 | 总方差 | 偏移平方 | 位移误差 |\n|---|---:|---:|---:|---:|')
    table(['within','between','total','motion_shift','motion'])
    base=d['total']['control']
    inside=d['within']['control']
    print(f"\n不分裂组中，排列带来的条件方差占二十步位移总方差的 **{inside/base:.2%}**，"
          f"其余 {d['between']['control']/base:.2%} 是条件均值的批间方差。"
          "首份梯度的分组方差与二十步位移的条件方差在不同阶段测量，不能用一个的降幅推算另一个的收益上限。"
          "按事前判据，单凭首份的分组方差降低不能宣布分裂有效。")
    print('\n下表将位移均方误差的变化拆成三项。前四个数值列均除以不分裂的总方差，前三列相加得到第四列。最后一列单独以不分裂的排列方差为分母。')
    print('\n| 规则 | 批间贡献 | 排列贡献 | 偏移平方贡献 | 总变化 | 排列项相对自身基准 |')
    print('|---|---:|---:|---:|---:|---:|')
    for name,label in [('head','收益除以时长'),('price','收益减去成本')]:
        comp=[(d[k][name]-d[k]['control'])/base for k in ('between','within','motion_shift','motion')]
        near(sum(comp[:3]),comp[3])
        print('| '+label+' | '+' | '.join(f'{u:+.3%}' for u in comp)+f' | {comp[1]*base/inside:+.2%} |')
    print('\n这些分项只解释点估计。是否支持变化仍按上表的同时区间判定。')
    print('\n第一份梯度的分组方差按不放回抽取四分之一行逐卡精确计算。其余三份与它相关。冻结梯度时，依次等权累加四份的分组误差为零。实际训练包含梯度裁剪、自适应学习率和 Adam，直接用二十步后的参数变化量计算。')
    print('\n## 实际占用和回放检查\n')
    print('| 规则 | 新增副本 | 段内新增副本步数 | 两路合计步数（含上一段延续） | 计入的新开局 | 结束路径 |\n|---|---:|---:|---:|---:|---:|')
    for m in ARMS:
        t=x['traffic'][m]
        print('| '+NAME[m]+' | '+' | '.join(f'{t[k]:,}' for k in ('forks','children_steps','active','fresh','terminal'))+' |')
    print('\n每组计入 33,554,432 仿真步。分裂后的结束路径可能来自同一个开局。重放使用当批实际观测、动作、原分布、回报、标准化优势和逐行权重，核对两次排列的每个小批和二十步学习率。')
    q=p['pilot']
    note='两次 A 的模型和记录都逐项一致。' if q['equal'] else '两次 A 的记录未完全一致，排列内波动可能包含数值执行误差。'
    print(f"\n另用两个独立短测批次按 A、B、A 顺序验证。{note}两次 A 位移的最大相对差为 {q['max_repeat']:.3g}，抽查单行平方范数的最大相对误差为 {q['max_row']:.3g}，整批梯度相对独立反传的最大误差为 {q['max_oracle']:.3g}。短测未进入正式估计。")
    print('\n[事前方案与分辨力](PPO_SHUFFLE_CN.md) · [汇总](shuffle76formal.json) · [短测](shuffle76pilot.json) · [重放](shuffle_replay.py) · [记录核验](shuffle_audit.py) · [区间计算](shuffle_stats.py)')


if __name__=='__main__':
    root=Path(sys.argv[1])
    render(proof(root,'formal'),proof(root,'pilot'))
