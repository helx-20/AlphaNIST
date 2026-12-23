"""Generate the five-bank overview and cross-check every published count."""
import json
from pathlib import Path

from trials_index import LABEL
from fixed_five import verify

ROOT=Path(__file__).parent
GRIDS={"9":["bandweak","band","bandfirm","bandtotal"],
       "10":["jointcost","jointsoft","jointfail","bytask"],
       "11":["exceptplug","lowplug","onlyplug","eighth"],
       "12":["hazards","delays","afterfive","latehazard"],
       "13":["softtime","producttime"],
       "14":["retainbroad","retainmean"],
       "15":["protect","protectret"],
       "16":["strata","stratarisk"],
       "17":["weaklong","celllong"],
       "18":["bandlong","bandvar"],
       "19":["bandfloor","bandlimit"],
       "20":["bandfront","bandback"],
       "21":["bandlight","bandheavy"],
       "22":["nested","halftask"],
       "23":["tasklight","taskheavy"],
       "24":["bandstrata","taskstrata"],
       "25":["latelight","lateheavy"],
       "26":["afterone","aftersixteen"],
       "27":["laterecent","latelong"],
       "28":["latetask","lateband"]}
REFS={'original':('89e70245',101290,'原机'),'eight':('2695df90',101330,'八卡机')}
TASKS=['gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45']
SEEDS=[8741,2454000,2454100,2454200,2454300]


def checked(z,w):
    verify(z)
    assert z['wave']==w and z['reference']=='ordinary' and z['tasks']==TASKS
    assert z['order']==['ordinary',*GRIDS[str(w)]] and z['trials']==102400
    assert z['machine']==('original' if w==11 else 'eight')
    short,ordinary,_=REFS[z['machine']]
    assert z['totals']['ordinary']['sha'].startswith(short)
    assert z['totals']['ordinary']['success']==ordinary
    rec=z['records']
    assert [q['seed'] for q in rec]==SEEDS
    assert sum(sum(q['slots']) for q in rec)==z['slots']==37530
    for m in z['order']:
        v=z['totals'][m]
        rows=[q['models'][m] for q in rec]
        assert {q['sha'] for q in rows}=={v['sha']}=={z['training'][m]['sha']}
        assert v['success']==sum(q['success'] for q in rows)==sum(v['by_task'])
        assert abs(v['macro']-v['success']/z['trials'])<1e-12
        for k in ('by_task','safety','timeout'):
            assert [sum(c) for c in zip(*(q[k] for q in rows))]==v[k]
        assert [sum(c) for c in zip(v['by_task'],v['safety'],v['timeout'])]==[20480]*5
        if m=='ordinary':
            continue
        d=z['contrasts'][m]
        assert d['net']==d['wins']-d['losses']==v['success']-ordinary
        assert d['by_bank']==[q['models'][m]['success']-q['models']['ordinary']['success'] for q in rec]
        assert d['by_task']==[a-b for a,b in zip(v['by_task'],z['totals']['ordinary']['by_task'])]
        assert abs(d['net']/1024-d['macro']['pp'])<1e-10
    return z


def signed(x):
    return '、'.join(f'{n:+d}' for n in x)


def render(root=ROOT):
    rows=[]
    seen=set()
    for p in root.glob('develop[0-9]*.json'):
        w=int(p.stem[len('develop'):])
        z=checked(json.loads(p.read_bytes()),w)
        for i,m in enumerate(z['order'][1:]):
            assert m not in seen
            seen.add(m)
            rows.append((z['machine'],w,i,m,z['totals'][m],z['contrasts'][m]))
    assert rows
    out=['# 风险重采样的五库开发结果','',
         f'下表收录 {len(rows)} 个已完成五库评测的候选。各方法只训练一次，'
         '使用相同的第 53,000 次更新检查点、原奖励和优化器状态，关闭熵奖励。'
         '两张卡的种子为 66 和 67，共同训练一个策略。每组续训 1,000 次，合计 262,144,000 个环境步。','',
         '每个终点评测 102,400 局，覆盖 37,530 个不同初态槽。五项任务各 20,480 局，'
         '完成装配且没有安全失败才计成功。每台机器复用本机的普通 PPO。'
         '下表按机器分列，各自按平均成功率排序。','',
         '**开发排名不能证明增益可以复现。** 同一组种子和五个库被反复用于调参。'
         '95% 区间按任务和库在同一初态槽上配对重抽，只反映评测样本的波动，未校正多次尝试。'
         '最终复核更换训练种子，始终沿用[这五张表](ITERATION.md)。因此可检验在固定库上能否复现，无法排除反复筛选带来的偏高。','']
    for host in ('eight','original'):
        group=sorted((q for q in rows if q[0]==host),key=lambda q:(-q[4]['success'],q[1],q[2]))
        if not group:
            continue
        sha,n,name=REFS[host]
        out+=[f'## {name}与同机普通 PPO 的比较','',
              f'普通 PPO（模型 {sha}）成功 {n:,} 局，平均成功率 {n/102400:.3%}。','',
              '| 组号及数据 | 方法 | 成功局数 | 平均成功率 | 净增成功局数 | 增益及 95% 区间（百分点） |',
              '|---|---|---:|---:|---:|---:|']
        for _,w,i,m,v,d in group:
            a,b=d['macro']['interval']
            out.append(f"| [{w}](develop{w}.json) | {LABEL[m]} | {v['success']:,} | {v['macro']:.3%} | "
                       f"{d['net']:+d} | {d['macro']['pp']:+.3f} [{a:+.3f}, {b:+.3f}] |")
        out.append('')
    out+=['## 把净增成功局数按任务和库拆开','',
          '任务依次为大齿轮、16 毫米销、12 毫米销、8 毫米圆销和 RJ45。'
          '库依次为 8741、2454000、2454100、2454200 和 2454300。'
          '赢指只有方法成功，输指只有普通 PPO 成功。每行的五项任务之和、五库之和均等于赢的局数减去输的局数。','',
          '| 组 | 代码名 | 赢 | 输 | 五项任务 | 五个评测库 |','|---|---|---:|---:|---|---|']
    for _,w,i,m,v,d in sorted(rows,key=lambda q:q[1:3]):
        out.append(f"| {w} | {m} | {d['wins']:,} | {d['losses']:,} | {signed(d['by_task'])} | {signed(d['by_bank'])} |")
    out+=['','[调参方案](ITERATION.md) · [前八组](RESULTS_CN.md) · [开局抽样](RESET_STUDIES.md) · '
          '[第 9 组预测诊断](BAND_CN.md) · [第 12 组失败类型](LATE_CN.md) · [失败采样与历史补测](YIELD_CN.md) · [方法间直接比较](METHODS_CN.md) · [评测汇总](five_development.py) · [独立重算](five_replay.py)','']
    return '\n'.join(out)


if __name__=='__main__':
    print(render(),end='')
