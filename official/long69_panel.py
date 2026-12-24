"""Read the additional trajectories only after each arm has reached the fixed endpoint."""
from pathlib import Path
import sys
from math import isclose
from fixed_five import TASKS,verify
from long69_note import LABELS,DOCS,PREVIOUS,record,series,percent,interval,key
from long69_source import KINDS

FILES={'pair':'MORE_PAIR_CN.md','pool':'MORE_POOL_CN.md','all':'MORE_ALL_CN.md'}
NAMES=('大齿轮','16 mm 插销','12 mm 插销','8 mm 插杆','RJ45')
HEAD={'pair':'两条重采样策略延到 69,000 轮的结果','pool':'69,000 轮的重采样与同预算均匀组','all':'四条策略在第 69,000 轮的五库结果'}


def families(d,which):
    expected={} if which=='pair' else {'versus_uniform':'moreflat69','own_earlier_endpoint':None}
    clean=d['pairs']['clean']
    joint={}
    assert set(d['simultaneous'])==set(expected)
    for family,ref in expected.items():
        obj=d['simultaneous'][family]
        labels=[f"{m}69_minus_{ref or PREVIOUS[m]+'65'}" for m in KINDS[:2]]
        assert obj['labels']==labels and set(obj['intervals'])==set(labels)
        assert obj['metric']=='clean' and 0<=obj['radius']<=200
        for label in labels:
            pp=clean[label]['macro']['pp']
            lo,hi=obj['intervals'][label]
            assert isclose(lo,pp-obj['radius'],abs_tol=1e-10) and isclose(hi,pp+obj['radius'],abs_tol=1e-10)
            joint[label]=interval((lo,hi))
    return joint


def identity(d,keyname):
    return (d['training'][keyname],d['totals'][keyname],d['counts'][keyname],
            [(x['models'][keyname],x['logs'][keyname]) for x in d['records']])


def read(folder,which):
    assert which in FILES
    f,d=record(folder,which,69000)
    joint=families(d,which)
    ordered=list(KINDS[:{'pair':2,'pool':3,'all':4}[which]])
    assert d['group']==ordered
    reference=verify(d)
    common={}
    for k in ordered:
        _,_,times,items=series(folder,k,69000)
        end=times[69000][1]
        assert verify(end)==reference and set(end['order'])<=set(d['order'])
        for name in end['order']:
            assert identity(d,name)==items[name]
        for metric,rows in end['pairs'].items():
            for name,v in rows.items():
                full=d['pairs'][metric][name]
                assert [v[x] for x in ('net','by_task','by_bank','won','lost')]==[full[x] for x in ('net','by_task','by_bank','won','lost')]
                for low,high in zip(v['macro']['interval'],full['macro']['interval'],strict=True):
                    assert abs(low-high)<1e-9
        for m,info in items.items():
            assert m not in common
            common[m]=info
    assert len({e[1]['sha'] for e in common.values()})==len(common)
    return f,d,joint,common


def compare(d,indices,band):
    with_band=any(k in band for _,k in indices)
    header=' 同时 95% 区间 |' if with_band else ''
    print(f'| 比较 | 净增成功 | 百分点 | 单项 95% 区间 |{header} 安全失败增减 | 纯超时增减 |')
    print('|---|'+'---:|'*(5+int(with_band)))
    for title,label in indices:
        a,b,c=[d['pairs'][field][label] for field in ('clean','safety','timeout')]
        assert a['net']+b['net']+c['net']==0
        assert all(i+j+k==0 for i,j,k in zip(a['by_task'],b['by_task'],c['by_task'],strict=True))
        assert all(i+j+k==0 for i,j,k in zip(a['by_bank'],b['by_bank'],c['by_bank'],strict=True))
        v=a['macro']
        extra=f" {band.get(label,'—')} |" if with_band else ''
        print(f"| {title} | {a['net']:+,} | {v['pp']:+.3f} | {interval(v['interval'])} |{extra} {b['net']:+,} | {c['net']:+,} |")
    print()


def line(k,t):
    if k!='span' and t==64:
        return PREVIOUS[k]+'64'
    return key(k,t*1000)


def show(folder,which):
    f,d,joint,track=read(folder,which)
    group=d['group']
    print('# '+HEAD[which]+'\n')
    print('，'.join(LABELS[k]+' **'+percent(d['counts'][k+'69']['clean'])+'**' for k in group)+'。\n')
    print('每条训练都使用官方 54,000 轮起点。大库各组在第 58,000 轮和 64,000 轮关熵前分别恢复，'
          '沿用开熵训练直到 68,000 轮，第 68,001 到 69,000 轮关熵。以下“原 65,000”是较早关熵的一条分支。'
          '所有大库组都使用 262,144 个初态。第 64,000 轮重启后的两卡种子编号为 70 和 71。\n')
    if 'span' in group:
        print('官方自适应 PPO 从原机 59,000 轮检查点恢复，全程开熵至 69,000 轮。该组的训练初态库、抽样历史、熵设置和重启轮次均不同，'
              '与它比较时，差异包含整条训练流程的影响。\n')
    print(f'![第 64,000 至 69,000 轮的五任务等权成功率](long69{which}.png)\n')
    print('## 同一套五库的成功率\n')
    print('| 轮次 | '+' | '.join(LABELS[k] for k in group)+' |')
    print('|---|'+'---:|'*len(group))
    for t in range(64,70):
        print(f'| {t},000 | '+' | '.join(percent(track[line(k,t)][2]['clean']) for k in group)+' |')
    print('\n| 终点方法 | 成功 | 安全失败 | 纯超时 | 100 步内成功 | '+' | '.join(NAMES)+' |')
    print('|---|'+'---:|'*9)
    for k in group:
        name=k+'69'
        total=d['totals'][name]
        c=d['counts'][name]
        print('| '+LABELS[k]+' | '+' | '.join(f'{c[x]:,}' for x in ('clean','safety','timeout','by100'))+
              ' | '+' | '.join(f'{n/204.8:.3f}%' for n in total['by_task'])+' |')
    print('\n## 各自多训到第 69,000 轮的变化\n')
    old=[]
    for k in group:
        anchor,tag=('adaptive59','官方 59,000') if k=='span' else (PREVIOUS[k]+'65','原 65,000')
        old.append((LABELS[k]+' 减'+tag,k+'69_minus_'+anchor))
    compare(d,old,joint)
    print('## 同轮次下的训练方法差异\n')
    diff=[]
    if 'moreflat' in group:
        diff.extend((LABELS[k]+' 减均匀组',k+'69_minus_moreflat69') for k in KINDS[:2])
    diff.append(('加分裂减不分裂','moretree69_minus_moreplain69'))
    if 'span' in group:
        diff.extend((LABELS[k]+' 减官方组',k+'69_minus_span69') for k in KINDS[:3])
    compare(d,diff,joint)
    if 'moreflat' in group:
        print('## 延长之后与均匀组的差距变化\n')
        print('用第 69,000 轮的方法与均匀组之差，减去原第 65,000 轮的相同差值。正值表示相对均匀组的表现有所改善。\n')
        compare(d,[(LABELS[k],k+'_relative_gain') for k in KINDS[:2]],joint)
    print('## 最后 1,000 轮的变化\n')
    compare(d,[(LABELS[k]+' 减各自 68,000',k+'69_minus_'+k+'68') for k in group],joint)
    print('此表比较同一路径关熵前后的实测成绩。另有从第 68,000 轮重启并[继续开熵的路径](REACH_CN.md)，重启时仿真状态和训练随机数流也有变化，无法单独估计关熵的作用。\n')
    print('## 口径与复核\n')
    print('每个模型独立执行固定五库 102,400 局，每任务 20,480 局，随机动作、0.9 倍限幅、15 秒。'
          '五任务等权，成功、安全失败、纯超时三项互斥。百步内成功是成功局的子集。'
          '初态槽共 37,530 个，按测试表和任务分层，以槽为单位配对重抽 5,000 次。'
          '所有模型使用同一套已经反复使用的评测库。每组只有一次训练，重抽区间未计入训练波动。\n')
    if joint:
        print('同时区间分两组计算。第一组覆盖两条重采样分别对各自原 65,000 轮的成功率差，第二组覆盖两条重采样分别对均匀组的成功率差。'
              '每组内用两项差值重抽时最大绝对偏差的 95% 分位数作共同半宽。两组之间及其他比较未合并校正。\n')
    print(' · '.join(f'[{LABELS[k]}]({DOCS[k]})' for k in group))
    print(f'\n[联合统计]({f}) · [统计程序](long69_report.py) · [表格核验](long69_panel.py)')


if __name__=='__main__':
    show(Path(sys.argv[1]),sys.argv[2])
