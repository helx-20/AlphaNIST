"""Check each result on disk and render paired natural-reset fork trajectories."""
from pathlib import Path
import sys,json
import numpy as np
from fixed_five import verify,STAMP
from renew_report import check_sources,label,same,renew
from renew_stats import contrasts,STAT,ARMS,AGES,PRICE,pair_keys

TITLE={'plain':'不分裂','duration':'时长校正','head':'学习打分','price':'净收益排序'}
TASKS=('大齿轮','16 毫米插销','12 毫米插销','8 毫米插杆','RJ45')
SUMMARY=('average','slope','late_minus_early')


def key(m,a):
    return f'renew{m}{a}.json'


def collect(root,through,arms=ARMS):
    assert arms in (ARMS,PRICE)
    assert through in AGES
    point={}
    train={}
    for a in range(73,through+1):
        base=f'steady76plain{a}.json'
        ref=json.loads((root/base).read_bytes())
        verify(ref)
        for m in arms[1:]:
            d=json.loads((root/key(m,a)).read_bytes())
            verify(d)
            assert d['slots']==37530 and d['trials']==102400 and d['manifest']==STAMP
            check_sources(d['training'],('plain',m),(a,))
            assert d['control_reports']=={base:renew.digest(root/base)}
            same(d,ref,[label('plain',a)])
            for h in ('plain',m):
                n=label(h,a)
                r=d['totals'][n]
                t=d['training'][n]
                assert r['sha']==t['sha'] and r['success']==sum(r['by_task'])
                assert r['success']+sum(r['safety'])+sum(r['timeout'])==102400
                assert point.setdefault((h,a),r)==r
                assert train.setdefault(n,t)==t
            for name,field in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
                y=d['pairs'][m+'_minus_plain'][str(a)][name]
                val=np.subtract(point[m,a][field],point['plain',a][field])
                assert val.tolist()==y['by_task'] and sum(val)==y['net']==sum(y['by_bank'])
                assert y['net']==y['increases']-y['decreases']
    return point,train


def check_end(root,point,train,arms=ARMS):
    assert arms in (ARMS,PRICE)
    d=json.loads((root/('renewJoint76.json' if arms==ARMS else 'priceJoint76.json')).read_bytes())
    verify(d)
    check_sources(d['training'],arms,AGES)
    assert d['training']==train and d['totals']=={label(m,a):r for (m,a),r in point.items()}
    assert d['point_reports']=={key(m,a):renew.digest(root/key(m,a)) for m in arms[1:] for a in AGES}
    s=d['simultaneous']
    assert s['family']==21 and s['replicates']==5000 and s['labels']==list(STAT)
    raw=np.array([[point[m,a]['success'] for a in AGES] for m in arms])
    values=contrasts(raw/1024.)
    for i,(m,b) in enumerate(pair_keys(arms)):
        tag=m+'_minus_'+b
        r=s['comparisons'][tag]
        stat=r['stats']
        np.testing.assert_allclose(values[i],[stat[k]['pp'] for k in STAT],atol=1.e-10)
        for k in STAT:
            x=stat[k]
            np.testing.assert_allclose(x['joint'],x['pp']+s['multiplier']*x['se']*np.array([-1.,1.]),atol=1.e-10)
            np.testing.assert_allclose(x['pp'],np.mean(x['by_task']),atol=1.e-10)
        for k in ('pp','joint'):
            np.testing.assert_allclose(stat['endpoint_per_thousand'][k],np.asarray(stat['76'][k])/4.)
        assert r['positive_average']==(stat['average']['joint'][0]>0)
        assert r['positive_all']==all(stat[k]['joint'][0]>0 for k in SUMMARY)
    return d


def name(m,b):
    return TITLE[m]+' − '+TITLE[b]


def estimate(z):
    a,b=z['joint']
    return f"{z['pp']:+.4f} [{a:+.4f}, {b:+.4f}]"


def outcome(d,arms=ARMS):
    design='RENEW_DESIGN_CN.md' if arms==ARMS else 'PRICE_DESIGN_CN.md'
    comp=d['simultaneous']['comparisons']
    print('## 同等训练步数下的成功率和斜率\n')
    print('差值都按前者减后者。四点均值和后半段相对前半段的变化用百分点表示。斜率和终点差除以四用百分点每千轮表示。括号内是同时 95% 区间。')
    print('\n| 比较 | 四点平均差 | 过起点斜率差 | 后两点减前两点的差值变化 | 终点差除以四 |')
    print('|---|---:|---:|---:|---:|')
    for m,b in pair_keys(arms):
        r=comp[m+'_minus_'+b]['stats']
        print('| '+name(m,b)+' | '+' | '.join(estimate(r[k]) for k in (*SUMMARY,'endpoint_per_thousand'))+' |')
    print(f'\n按[事先约定]({design})，平均差、斜率差、后半段扩大量的同时区间下端均大于零，才把这一段记为平均领先且优势继续扩大。')
    for m,b in pair_keys(arms):
        r=comp[m+'_minus_'+b]
        if r['positive_all']:
            s='平均领先且优势继续扩大'
        elif r['positive_average']:
            s='平均领先，但未同时满足加速条件'
        elif r['stats']['average']['joint'][1]<0:
            s='四点平均落后'
        else:
            s='四点平均差的同时区间包含零，未达到加速条件'
        print('\n- '+name(m,b)+'，'+s+'。')
    print('\n## 每千轮的配对差值\n')
    print('| 比较 | 轮次 | 成功率差（百分点） | 多成功 | 少成功 | 安全失败增减 | 纯超时增减 | 百步内成功增减 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for m,b in pair_keys(arms):
        tag=m+'_minus_'+b
        for a in map(str,AGES):
            v=d['pairs'][tag][a]
            c=v['clean']
            y=comp[tag]['stats'][a]
            assert y['pp']-1.e-9<c['net']/1024.<y['pp']+1.e-9
            assert c['net']==c['increases']-c['decreases']==-v['safety']['net']-v['timeout']['net']
            print(f"| {name(m,b)} | {a},000 | {estimate(y)} | {c['increases']:,} | {c['decreases']:,} | {v['safety']['net']:+,} | {v['timeout']['net']:+,} | {v['by100']['net']:+,} |")
    print('\n多成功、少成功分别统计两组同一测试位置上仅前者成功、仅后者成功的局数。其余三列按净局数统计。')
    print('\n每次按表和任务分层，配对重抽 37,530 个初态槽，三组四点共用同一次抽取。重抽 5,000 次，按各自重抽标准误缩放后，取 21 项绝对偏差最大值的 95% 分位数。21 项含三组比较各四个单点差、一个平均差、一个斜率差及一个前后半段差。终点差除以四的区间按原终点区间缩放。')


def timing(root,point,arms=ARMS):
    clock='renewTime76.json' if arms==ARMS else 'priceTime76.json'
    d=json.loads((root/clock).read_bytes())
    assert set(d)==set(arms)
    print('\n## 实际训练用时\n')
    print('每组 4,000 轮共 1,048,576,000 个仿真步。下表按日志逐轮相加，另列两进程中较长的训练总计时。单位为分钟。')
    print('\n| 训练 | 环境采样 | 学习与刷新 | 总计时 | 相对不分裂总用时 |')
    print('|---|---:|---:|---:|---:|')
    for m in arms:
        r=d[m]
        assert r['model']['sha']==point[m,76]['sha'] and [q['end'] for q in r['rows']]==[73000,74000,75000,76000]
        assert abs(r['collect']+r['learn']-r['seconds'])<1.2
        spent=max(r['training'])
        pct=spent/max(d['plain']['training'])-1
        print(f"| {TITLE[m]} | {r['collect']/60:.2f} | {r['learn']/60:.2f} | {spent/60:.2f} | {pct:+.2%} |")
    print('\n学习计时含第 2,000 和 4,000 次更新时的风险刷新。总计时还包括分项外的开销，未加五库评测。三组使用同一台机器的不同双卡，且不完全同时运行。时间差只描述本次运行，不能全部归因于分裂。成功率与斜率仍按相同仿真预算比较。')
    print(f'\n[计时数据]({clock}) · [从训练日志复算](renew_time.py)')


def render(root,through,arms=ARMS):
    point,train=collect(root,through,arms)
    main=arms==ARMS
    design='RENEW_DESIGN_CN.md' if main else 'PRICE_DESIGN_CN.md'
    ref=json.loads((root/'steady76plain73.json').read_bytes())
    start=ref['counts']['r73plain72']['clean']
    assert ref['training']['r73plain72']['sha']=='ca3791cc5c99c418b90de1cbdbc31dbf0edd687ebb518340951896cc274bbef0'
    title='借自然结束的道做分裂，开熵续训能否更快提升成功率' if main else '扣除额外步数的分裂排序能否加快开熵续训'
    print('# '+title+'\n')
    print(f'三组从同一份 72,000 轮策略恢复，起点实测 {start:,} / 102,400，成功率 {start/1024:.3f}%。原二值奖励、熵系数 0.006 和初态重采样方法相同。每千轮均消耗 262,144,000 个仿真步，分裂后的副本步数也计入。')
    if not main:
        print('\n复用已有不分裂组和学习打分组。学习打分按预计节省的梯度方差除以预计步数排序，分母最小取 8 步。净收益组改为从同一节省量中减去 89.64 乘预计步数，仅选择差值为正的候选。两组都只使用刚结束的道，每个来源一分为二，原道与副本各半权。分裂模型不再更新，初态风险模型仍每两千轮更新。')
    else:
        print('\n不分裂组复用此前完成的同起点续训。时长校正组把加权失败方差除以预计剩余步数，学习打分组单独预测多走一路能省下的梯度方差和所需步数。分裂打分模型保持冻结，各组开局风险模型每两千轮用自身数据更新。')
    print('\n每条只训练一次，复用的对照和五库结果已在开发中看过。下列差值只比较本次训练，区间只反映测试初态差异。')
    if through==76:
        print()
        outcome(check_end(root,point,train,arms),arms)
    else:
        print(f'\n目前三组均测到 {through},000 轮。等四个千轮点都完成后，再按[预定方案]({design})计算斜率和同时区间。')
    print('\n## 五库实测结果\n')
    print('| 轮次 | 训练 | 成功 | 成功率 | 安全失败 | 纯超时 | 相对不分裂多成功 |')
    print('|---:|---|---:|---:|---:|---:|---:|')
    for a in range(73,through+1):
        for m in arms:
            q=point[m,a]
            f=f'steady76plain{a}.json' if m=='plain' else key(m,a)
            net='—' if m=='plain' else f"{q['success']-point['plain',a]['success']:+,}"
            print(f"| {a},000 | [{TITLE[m]}]({f}) | {q['success']:,} | {q['success']/1024:.3f}% | {sum(q['safety']):,} | {sum(q['timeout']):,} | {net} |")
    print('\n## 各任务净增成功局数\n')
    print('每个检查点每项任务 20,480 局。分项用于解释总数的来源。')
    print('\n| 比较 | 轮次 | '+' | '.join(TASKS)+' | 合计 |')
    print('|---|---:|'+'---:|'*6)
    for m,b in pair_keys(arms):
        for a in range(73,through+1):
            nums=np.subtract(point[m,a]['by_task'],point[b,a]['by_task'])
            assert sum(nums)==point[m,a]['success']-point[b,a]['success']
            print(f"| {name(m,b)} | {a},000 | "+' | '.join(f'{v:+,}' for v in [*nums,sum(nums)])+' |')
    print('\n每个检查点都由单份策略随机采样动作，评测按 0.9 倍限幅，时限 15 秒。逐表卡号均为 0、0、1、0、1。已核验起点模型、两卡首轮状态、初态槽次序、五库及各评测的策略摘要。')
    links='[复算](renew_report.py) · [区间](renew_stats.py) · [测试](test_renew_report.py)'
    if through==76:
        timing(root,point,arms)
        if not main:
            from price_counts import counts
            counts(root)
        joint='renewJoint76.json' if main else 'priceJoint76.json'
        links+=f' · [三组联合汇总]({joint})'
    print('\n'+links)


if __name__=='__main__':
    assert len(sys.argv)==3 or (len(sys.argv)==4 and sys.argv[3]=='price')
    render(Path(sys.argv[1]),int(sys.argv[2]),ARMS if len(sys.argv)==3 else PRICE)
