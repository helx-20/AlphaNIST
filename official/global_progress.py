"""Render only complete stages from the original five-table manifests."""
from pathlib import Path
import json
import sys

from fixed_five import verify,STAMP
from five_banks import OFFICIAL

NAMES={'adaptive54':'官方起点','adaptive':'官方续训','poolplain':'固定，初态','pooltree':'固定，初态加分裂',
       'flowplain':'更新，初态','flowtree':'更新，初态加分裂'}
METHODS=list(NAMES)[2:]
PAIRS=(('pooltree','poolplain'),('flowtree','flowplain'),('flowplain','poolplain'),('flowtree','pooltree'))


def signed(q):
    return ('0' if q==0 else f'{q:+,}').replace('-','−')


def effect(c):
    lo,hi=c['macro']['interval']
    pp=c['macro']['pp']
    assert abs(pp-100*c['net']/102400)<1.e-10
    return f'{pp:+.3f} [{lo:+.3f}, {hi:+.3f}]'.replace('-','−')


def records(folder,last):
    assert last in range(55,60)
    bank=None
    seen={}
    models=set()
    for age in range(55,last+1):
        name=f'global{age}both.json'
        r=json.loads((folder/name).read_bytes())
        rows=verify(r)
        if bank is None:
            bank=rows
        assert rows==bank and r['parent']==OFFICIAL and r['fixed_suite']==STAMP
        assert r['at']==age*1000 and r['group']=='both' and r['closed_endpoint']==(age==59)
        assert r['counts']['adaptive54']['clean']==100823
        assert r['order']==[s+str(age) for s in (*METHODS,'adaptive')]
        for method,row in r['counts'].items():
            assert row['safety']+row['timeout']+row['clean']==102400
            assert row['by100']<=row['clean']
            for key,n in row.items():
                assert sum(r['by_task'][method][key])==n
            if method=='adaptive54':
                continue
            col=r['arm_names'][method]
            run=r['training'][col]
            assert run['age']==r['at'] and run['parent']==OFFICIAL and run['sha'] not in models
            models.add(run['sha'])
            assert r['totals'][col]['success']==row['clean']
            if method in METHODS:
                assert run['entropy_off']==(1000 if age==59 else 0)
                assert len(run['refresh'])==((age-54)//2 if method.startswith('flow') else 0)
                if age>55:
                    old=seen[method]
                    for k in ['training','refresh']:
                        if k=='refresh':
                            assert old[k]==run[k][:len(old[k])]
                        else:
                            assert sum(x[0] for x in run[k])-sum(x[0] for x in old[k])==262144000
                seen[method]=run
        for contrast in r['pairs'].values():
            a,b=contrast['candidate'],contrast['reference']
            for key,c in contrast['outcomes'].items():
                assert c['net']==c['won']-c['lost']==sum(c['by_task'])==sum(c['by_bank'])
                assert c['net']==r['counts'][a][key]-r['counts'][b][key]
                effect(c)
        yield age,name,r


def render(folder,last):
    data=list(records(folder,last))
    sources=json.loads((folder/'globalSources63.json').read_bytes())
    assert sources['parent']==OFFICIAL and sources['steps']==262144000 and sources['last_included_birth']==31650
    for arm,row in sources['arms'].items():
        m=data[0][2]['training'][arm+'55']
        assert m['sha']==row['model'] and m['log']==row['log']
    print('# 从官方第 54,000 轮出发的五库成绩')
    print()
    print('终点固定为第 59,000 轮。每条训练只用一对进程种子 66、67。官方续训一直开熵，大库四条在第 58,000 轮结束后关熵，均不重置环境。官方续训是外部参照。隔离初态重采样本身的作用还需同样大库、同样熵设置的均匀组。')
    print()
    print('所有方法都用同一套 102,400 局，任务等权，随机动作、0.9 倍限幅、15 秒。下表每个检查点都单独执行全程，不做推理路由。分裂只在训练中发生。所有区间按相同初态槽配对重抽 5,000 次，用百分点表示，未计入训练波动和反复筛选。')
    print()
    print('“更新”两条到第 56,000 轮才第一次重训分类器，之后的开局和分裂才受影响。55,000 和 56,000 轮的两次同配置差异反映并行训练的波动。')
    print()
    if last==59:
        print('![各千轮的成功率与分裂带来的净差及按槽配对区间](globalCurve63.png)\n')
    print('## 五任务等权成功率')
    print()
    print('| 轮次 | 方案 | 成功局 | 成功率 | 相对起点 | 相对同轮官方 | 差值与 95% 区间 | 安全失败 | 纯超时 | 100 步内成功 |')
    print('|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for age,name,r in data:
        counts=r['counts']
        for key,label in NAMES.items():
            if key=='adaptive54' and age>55:
                continue
            at=54000 if key=='adaptive54' else 1000*age
            v=counts[key]
            z=v['clean']
            delta=signed(z-counts['adaptive']['clean']) if key in METHODS else '—'
            text=effect(r['pairs'][key+'_minus_adaptive']['outcomes']['clean']) if key in METHODS else '—'
            print(f"| {at:,} | {label} | {z:,} | {z/1024:.3f}% | {signed(z-100823)} | {delta} | {text} | {v['safety']:,} | {v['timeout']:,} | {v['by100']:,} |")
    for title,groups in [('加分裂相比只重采初态',PAIRS[:2]),('更新分类器相比固定分类器',PAIRS[2:])]:
        print()
        print('## '+title)
        print()
        print('| 轮次 | 对比 | 多成功 | 差值与 95% 区间 | 大齿轮 | 16 mm 销 | 12 mm 销 | 8 mm 杆 | RJ45 | 安全失败变化 | 超时变化 |')
        print('|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for age,name,r in data:
            for a,b in groups:
                d=r['pairs'][a+'_minus_'+b]['outcomes']
                c=d['clean']
                label=NAMES[a].split('，')[0] if groups==PAIRS[:2] else NAMES[a].split('，')[1]
                if age<=56:
                    if groups==PAIRS[:2]:
                        label='运行一' if a=='pooltree' else '运行二'
                    else:
                        label+='，同配复跑'
                by=' | '.join(map(signed,c['by_task']))
                print(f"| {age*1000:,} | {label} | {signed(c['net'])} | {effect(c)} | {by} | {signed(d['safety']['net'])} | {signed(d['timeout']['net'])} |")
    print()
    print('## 首千轮，分裂采到了什么')
    print()
    print('每条训练都用 262,144,000 个仿真步。相同原始开局分裂后的多次失败只算一个失败开局，同一初态重新抽中则算另一次开局。按开局计算的有效失败量先把属于同一开局的失败路径权重求和，再用总和的平方除以各开局权重平方和。它只衡量权重集中程度。')
    print()
    print('| 方案 | 原始失败 | 失败开局 | 重复失败 | 每万步有效失败 | 留足时间的开局 | 其中的失败槽 | 等开局时的失败槽 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for j,arm in enumerate(METHODS):
        r=sources['arms'][arm]
        a,b,c=[r[k] for k in ('full','complete','matched')]
        assert a['paths']==a['roots']+a['extra'] and a['starts']>=b['starts']>=c['starts']
        if j%2:
            assert c['starts']==prev
        prev=c['starts']
        k='运行'+('一' if j<2 else '二')+'，'+NAMES[arm].split('，')[1]
        print(f"| {k} | {a['paths']:,} | {a['roots']:,} | {a['extra']:,} | {a['per_10k']['root_ess']:.3f} | {b['starts']:,} | {b['slots']:,} | {c['slots']:,} |")
    print()
    for k,l,change_a,change_b,n in [('poolplain','pooltree',-4253,72,3113957),('flowplain','flowtree',-3597,388,3120743)]:
        a,b=[sources['arms'][i] for i in (k,l)]
        assert b['complete']['slots']-a['complete']['slots']==change_a
        assert b['matched']['slots']-a['matched']['slots']==change_b and b['matched']['starts']==n
    print('最后三列只计到第 31,650 步为止的开局，每局都留足 350 步。两次加分裂后，出现过失败的不同初态分别少 4,253、3,597 个。逐卡截成相同抽取序列的共同前缀后，分别多 72、388 个。分裂提高了失败路径总数，但占用了原本可用于新开局的步数。策略也在变化，不能把成功率差异归因于覆盖数。')
    print()
    print('[方案](GLOBAL_CN.md) · [开局计数](global_sources.py) · [分母和权重](globalSources63.json) · [配对计算](global_paired.py) · [制表](global_progress.py)')
    print()
    print(' · '.join(f'[{age*1000:,} 轮]({path})' for age,path,_ in data))


if __name__=='__main__':
    render(Path(sys.argv[1]),int(sys.argv[2]))
