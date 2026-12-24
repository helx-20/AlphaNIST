"""Render the locked five-ranking comparison including all three terminal categories."""
from pathlib import Path
import json
import sys
from hashlib import sha256
import math

PIN='077c2a29695ff3ef7c5f6f987ac8db0d24068c25fa8cb2adb11db2465d7aa350'
RULES=dict(random='随机',time='只看时长',weight='权重和时长',gain='预测收益和时长',joint='三项合并')
PAIR=dict(weight_vs_time='权重和时长 − 只看时长',joint_vs_gain='三项合并 − 预测收益和时长',
          gain_vs_time='预测收益和时长 − 只看时长',joint_vs_weight='三项合并 − 权重和时长',
          interaction='权重与预测收益的交互项',joint_vs_random='三项合并 − 随机',time_vs_random='只看时长 − 随机')
END=dict(both_success='两路成功',one_failure='一成一败',both_failed='两路失败')


def checked(root):
    x=json.loads((root/'factor76formal.json').read_bytes())
    assert x['source']==PIN and not x['pilot'] and x['version']=='fz12' and x['batches']==64
    assert x['history']==sha256((root/'head76formal.json').read_bytes()).hexdigest()
    assert [(v['index'],v['rank']) for v in x['raw']]==[(i,j) for i in range(5000,5064) for j in range(2)]
    r=x['statistics']
    assert r['family']==60 and r['per_age']==16 and r['group']==list(RULES)
    assert r['seed']==765061 and r['replicates']==10000
    for row,t in zip(r['averages'],['32','64','96','128','all'],strict=True):
        y=x['desc'][t]
        c,v=row[:2]
        changes={}
        for i,k in enumerate(RULES):
            z=y['groups'][k]
            assert z['n']==y['per_group']
            for f in ('n','d','g','safety','timeout'):
                assert math.isclose(z[f],sum(q[f] for q in z['end'].values()),abs_tol=1.e-5)
            d,g=(z[f]/(3840*y['workers']) for f in ('d','g'))
            assert math.isclose(d,row[i+2],abs_tol=1.e-9) and math.isclose(g,row[i+7],abs_tol=1.e-8)
            changes[k]=d*v-(c+d)*g
        for key,cs in r['coefficients'].items():
            changes[key]=sum(changes[u]*h for u,h in zip(RULES,cs,strict=True))
        if r['defined']:
            for k,val in changes.items():
                s=r['comparisons'][t][k]
                assert math.isclose(val/(c*v),s['net'],abs_tol=1.e-9)
                if not s['constant']:
                    for p,sig in zip(s['joint'],[-1,1],strict=True):
                        assert math.isclose(p,s['net']+sig*s['se']*r['multiplier'],abs_tol=1.e-9)
    return x


def delta(q):
    if q['constant']:
        return f"{q['net']:+.3%}（固定）"
    l,h=q['joint']
    return f"{q['net']:+.3%} [{l:+.3%}, {h:+.3%}]"


def render(root):
    x=checked(root)
    s=x['statistics']
    d=x['desc']['all']
    print('# 分裂时，权重、预计收益和剩余时长分别起什么作用？\n')
    print(f"在同一份冻结的 72,000 轮策略上另采 64 个双卡批次。每个批次的五种规则共用同一批开局和候选来源，每种规则共选择 {d['per_group']:,} 对。相同来源只模拟一次副本，实际并集为 {d['union']:,} 对。")
    print('\n[预定方案](FORK_FACTOR_CN.md)中，四个非随机组共用同一份时长预测。按时长倒数排序后，可在分子中加入开局权重平方、未加权的预期方差收益或两者乘积。实际计算梯度时始终保留权重，二分后两路各取一半。')
    if s['defined']:
        z=s['comparisons']['all']
        print('\n## 计入仿真成本后的变化\n')
        print('负值表示单位步数的方差估计降低。各规则与不分裂比较，差中差和交互项也以不分裂为共同分母。方括号内为 60 项同时 95% 区间。')
        print('\n| 规则 | 相对不分裂 | 每份实测步数 | 每份预测步数 | 每份实测收益 | 每份预测收益 | 实测收益 / 步 |')
        print('|---|---:|---:|---:|---:|---:|---:|')
        for k,label in RULES.items():
            v=d['groups'][k]
            n=v['n']
            print(f"| {label} | {delta(z[k])} | {v['d']/n:.2f} | {v['time']/n:.2f} | {v['g']/n:,.1f} | {v['predicted']/n:,.1f} | {v['per_step']:.2f} |")
        print('\n| 等权汇总的对照 | 变化及区间 |')
        print('|---|---:|')
        for k,label in PAIR.items():
            print(f'| {label} | {delta(z[k])} |')
        print('\n交互项为三项合并减去权重和时长，再减预测收益和时长，最后加回只看时长。它比较因排序而选出的不同来源。')
    else:
        print('\n参照二阶矩在至少一次重抽中非正，相对区间不作解释。[原始收支](factor76formal.json)已保存。')
    print('\n## 终局分解\n')
    print('实测步数为两路从分裂到首次终止的长度平均值，再对各对求和。实际收益为两路梯度差扣除时长波动后的带符号估计。按终局分解只用于说明贡献，选择来源时无法看见结局。')
    print('\n| 规则 | 两路结局 | 对数 | 步数 | 总收益 | 收益占比 | 收益 / 步 | 安全失败 | 纯超时 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for k,label in RULES.items():
        q=d['groups'][k]
        for col,name in END.items():
            a=q['end'][col]
            frac=f"{a['g']/q['g']:.2%}" if q['g'] else '—'
            per=f"{a['per_step']:.2f}" if a['d'] else '—'
            print(f"| {label} | {name} | {a['n']:,} | {a['d']:,.1f} | {a['g']:,.1f} | {frac} | {per} | {a['safety']:,} | {a['timeout']:,} |")
    if s['defined']:
        print('\n## 分时点的检查\n')
        print('| 规则或比较 | 32 步 | 64 步 | 96 步 | 128 步 |')
        print('|---|---:|---:|---:|---:|')
        for k,label in {**RULES,**PAIR}.items():
            print('| '+label+' | '+' | '.join(delta(s['comparisons'][t][k]) for t in ('32','64','96','128'))+' |')
    print('\n双卡整批配对重抽 10,000 次。四个时点各有 16 批。主结果先等权汇总原始步数和方差，再计算比值。五项规则和七项对照在四时点及汇总上的区间共用同一临界值。结果只描述冻结策略下的原始梯度估计，不足以推断 PPO 的成功率。')
    print('\n[汇总及摘要](factor76formal.json) · [分组与核验](factor_report.py) · [区间](factor_analysis.py) · [测试](test_factor_report.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
