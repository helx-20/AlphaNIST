"""Render activation, timeliness, and actual rollout agreement for the validation-only pilot."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def repeat(folder,base):
    d=json.loads((folder/'routeRng64.json').read_bytes())
    assert d['common_spec']==sha(folder/'route_rng_check.py')
    assert d['seed']==base['seed']==2458000
    assert [a['seed'] for a in d['cross']]==list(range(d['seed'],d['seed']+8))
    print('\n## 在原卡重复执行同一规则\n')
    print('在第一张验证表上，全旧和开局 0.05 各从原始种子重跑一次。每种规则都与自己第一次的逐局结果配对。'
          '安全失败与纯超时互换只改变类别，不改变成败。\n')
    print('| 规则 | 首次成功 | 重跑成功 | 失败转成功 | 成功转失败 | 净变化 | 类别不同 | 长度不同 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    cases=[('old','全旧',base['old'][str(base['seed'])]),('initial','开局 0.05',base['checks']['start']['stats'])]
    for i,(k,label,ref) in enumerate(cases):
        r=d[k]
        assert r['case']==k and r['card']==i and len(r['states'])==8
        assert r['source']==ref['record'] and r['old_count']==ref['success']
        assert all(r[v]==ref['spec'][v] for v in ('mode','level'))
        c=r['comparison']
        a=c['transition']
        assert c['n']==20480==sum(sum(z) for z in a)
        assert c['gains']==a[1][0]+a[2][0] and c['losses']==sum(a[0][1:])
        assert c['category_changed']==20480-sum(a[j][j] for j in range(3))
        assert r['repeated_count']-r['old_count']==c['net']==c['gains']-c['losses']
        print(f"| {label} | {r['old_count']:,} | {r['repeated_count']:,} | {c['gains']:,} | {c['losses']:,} | "
              f"{c['net']:+d} | {c['category_changed']:,} | {c['length_changed']:,} |")
    equal=sum(v['equal'] for v in d['cross'])
    active=sum(v['common_actions'] for v in d['cross'])
    matched=sum(v['same_rng_active'] for v in d['cross'])
    assert 0<=matched<=active and 8<=equal<=3000
    other=sum(sum(d[k]['between_action_changes']) for k in ('old','initial'))
    print(f'\n只在这两次重跑中逐步记录了 CUDA 随机数状态。两种规则之间，3,000 次整批动作采样中有 '
          f'{equal:,} 次的采样前、后状态分别吻合。只看两边都没终止的道，{matched:,} / {active:,} 个动作'
          f'对应相同的采样状态。两次运行合计在连续动作采样之间观测到 {other:,} 次额外状态变化。\n')
    print('随机数状态一致时，策略、观测和动作分布仍可不同。首次运行没有逐步录制随机数，'
          '这里不能断言同一规则两次运行的每步噪声一致，也不能把所有结局变化归因于切换。'
          '该检查不参与阈值选择或五库计分。\n')
    print('[重复执行记录](routeRng64.json) · [逐步核对](route_rng_check.py)')


def render(folder):
    f=folder/'routePilot64.json'
    g=folder/'routeGrid64.json'
    s=folder/'routeStart64-poolplain55.json'
    d,grid,start=[json.loads(p.read_bytes()) for p in (f,g,s)]
    assert sha(g)==d['grid'] and sha(s)==d['start_check']
    assert grid['tables']==start['tables'] and start['proof']['key']=='poolplain55'
    assert [d['old'][str(k)] for k in grid['validation']]==grid['results']
    assert len(d['old'])==4 and d['seed']==grid['validation'][0] and d['pilot_level']==.05
    assert all(r['spec']['kind']=='validation' and r['excluded']==0 for r in d['old'].values())
    assert all(r['routing']['new']==0 for r in d['old'].values())
    pooled=list(d['calibration'].values())
    total=sum(a['n'] for a in pooled)
    fail=sum(sum(a['counts'][1:]) for a in pooled)
    assert total==81920 and fail==sum(r['valid']-r['success'] for r in d['old'].values())
    print('# 路由接线检查与阈值候选')
    print()
    print('本页只用四张开发验证表。旧策略固定在官方 54,000 轮。用全库只重采初态的第 55,000 轮模型测试切换和随机动作是否对齐。固定 0.05 仅用于这次检查，不能用来选择第 59,000 轮策略的阈值。')
    print()
    print('## 全旧策略的风险信号')
    print()
    print(f"在前两张验证表上汇总 {grid['observations']:,} 个动作前状态，按总风险分位数产生六个候选。以下回看全部四张验证表的 {total:,} 局，其中失败 {fail:,} 局。每列的分母固定为全部回合或全部失败回合。“提前”要求第一次超过阈值的动作序号比最后一个动作的序号至少小 6。")
    print()
    print('| 候选阈值 | 前两表超阈值步数占比 | 首帧触发局占比 | 曾触发局占比 | 首帧覆盖失败 | 曾触发覆盖失败 | 提前覆盖失败 |')
    print('|---:|---:|---:|---:|---:|---:|---:|')
    for i,(level,frac) in enumerate(zip(grid['levels'],grid['realized'],strict=True)):
        rows=[z['levels'][i] for z in pooled]
        assert all(r['level']==level for r in rows)
        exposed=lambda k:sum(r[k]['n'] for r in rows)/total
        hits=lambda k:sum(sum(r[k]['outcomes'][1:]) for r in rows)/fail
        fractions=[frac,exposed('initial'),exposed('any'),hits('initial'),hits('any'),hits('early')]
        print(f'| {level:.9g} | '+' | '.join(f'{p:.2%}' for p in fractions)+' |')
    print()
    print('上表只反映旧策略沿原轨迹能多早触发。超过阈值时，新策略能否挽回失败，必须实际切换并继续仿真。候选计算和正式执行使用单精度原值，显示时有舍入。')
    print()
    print('## 同一张表实际运行的四种选择')
    print()
    print('各跑 20,480 局，按相同初态、道号和动作采样的初始种子对齐。每局只计首次结束之前及结束当步。在同一道上选择对应策略自身的均值和标准差后，整批采样一次。每批第 1、2、81、375 步和两版原生随机动作逐道比对。')
    print()
    print('| 控制规则 | 成功局 | 成功率 | 开局选新 | 新动作占比 | 切换过的局 | 切换至少两次 | 切回旧的次数 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    a=d['old'][str(d['seed'])]
    b=d['new']
    tests=d['checks']
    for label,r in [('全旧',a),('全新',b),('开局 0.05',tests['start']['stats']),('逐步 0.05',tests['step']['stats'])]:
        assert r['initial']==a['initial'] and r['spec']['seed']==d['seed'] and not r['excluded']
        t=r['routing']
        assert t['actions']>0 and t['episodes']==20480 and t['to_old']+t['to_new']==t['switches']
        print(f"| {label} | {r['success']:,} | {r['macro']:.3%} | {t['new_at_start']:,} | {t['fraction']:.3%} | {t['changed']:,} | {t['multiple']:,} | {t['to_old']:,} |")
    c=tests['start']['matched']
    t=tests['step']['stats']['routing']
    assert c['common']==20480 and t['new_at_start']==c['at_start_new']
    x=c['vs_start_prediction']
    different=x['n']-sum(x['transition'][j][j] for j in range(3))
    print()
    gap='成功局数相同' if not x['net'] else f"实际比拼接预估{'多' if x['net']>0 else '少'}成功 {abs(x['net']):,} 局"
    print(f"开局选一次时，先按首帧分数从两条完整轨迹取对应结局，再与实际混合仿真比。{different:,} 局的成败类型不同，{c['length_mismatch']:,} 局用时不同，{gap}。正式首帧方案只借助端点扫描产生候选，验收使用真实重跑结果。")
    print()
    print('在抽查的步骤，同一步内选择新旧模型时，动作和对应的原生采样逐位相同。不同运行从相同的随机种子出发，没有逐步强制固定整条噪声序列。仿真本身也可能有差异。即使首帧选中同一策略，结束时间和结局也可能不同。这里没有区分两项原因的贡献。')
    print()
    print('本例的两种内点共用数值 0.05，控制新策略的步数仍可能相差很大。正式逐步和首帧各选自己的阈值。每个阈值只在验证数据上确定，锁定后重跑固定五张测试表。')
    print()
    print('[方案](ROUTING_CN.md) · [阈值精确值](routeGrid64.json) · [首帧扫描自检](routeStart64-poolplain55.json) · [原始汇总](routePilot64.json) · [逐帧复算](route_pilot.py) · [五库配对](route_holdout.py)')


    if (folder/'routeRng64.json').is_file():
        repeat(folder,d)


if __name__=='__main__':
    render(Path(sys.argv[1]))
