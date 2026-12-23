"""Cross-check both sources, then print observed training traffic and fixed-suite changes."""
import json
from pathlib import Path
import sys
import numpy as np
from development_yield import read,metrics
from development_table import checked
from state_risk import digest
from task_shares import METHODS,FIELDS,TASKS
from trials_index import LABEL


def table(root,path):
    d=json.loads(path.read_bytes())
    assert d['tasks']==list(TASKS)
    keys=[m for wave,names in METHODS.items() if wave<=d['cut'] for m in names]
    assert list(d['rows'])==keys
    items=[]
    for name,row in d['rows'].items():
        wave=row['wave']
        assert name in METHODS[wave]
        w=Path(__file__).with_name(f'develop{wave}.json')
        data=json.loads(w.read_bytes())
        checked(data,wave)
        assert data['machine']=='eight'
        rec=read(root,data,name)
        meta=metrics(rec)
        assert meta['model']==row['model'] and meta['log']==row['log']
        assert digest(root/'transport50/review'/(rec['stem']+'.json'))==row['training']
        c,f=row['counts'],row['fractions']
        assert tuple(f)==tuple(c)==FIELDS and all(len(v)==5 and min(v)>0 for v in c.values())
        for k in FIELDS:
            np.testing.assert_allclose(f[k],np.array(c[k])/sum(c[k]),atol=1.e-13,rtol=0)
        assert sum(c['steps'])==rec['total']['steps'] and sum(c['failures'])==rec['total']['failed']
        if name!='ordinary':
            assert np.array_equal(np.array([c[k] for k in FIELDS[1:5]]).T,rec['by_task'])
            history=[z for a in rec['ranks'] for z in a['history']]
            assert np.sum([h['draws'] for h in history],axis=0).tolist()==c['starts']
        change=data['totals'][name]['success']-data['totals']['ordinary']['success']
        assert name=='ordinary' or data['contrasts'][name]['net']==change
        items.append((name,w.name,'普通 PPO' if name=='ordinary' else LABEL[name],c,f,change))
    out=['# 重采样后五个任务各拿到了多少开局','',
         '同一轮开发试验在八卡机上进行，每个模型训练 262,144,000 个环境步。以下各组都没有中途分裂。'
         '只计真实的开局，计入开始的 8,192 路和训练结束时仍在进行的回合。'
         '五库净增局数均相对同机普通 PPO，每个模型评测 102,400 局。','',
         '| 方法 | 齿轮 | 16 毫米插销 | 12 毫米插销 | 8 毫米插杆 | RJ45 | 五库净增局数 |',
         '|---|---:|---:|---:|---:|---:|---:|']
    for name,fn,label,c,f,change in items:
        out.append(f'| [{label}]({fn}) | '+' | '.join(f'{x:.2%}' for x in f['starts'])+f' | {change:+d} |')
    out+=['','## RJ45 的开局数与仿真步数','',
          '每次开局记录抽中概率 $q_i$ 和五项等权、任务内均匀的目标概率 $p_i$。'
          '开局权重为 $w_i=p_i/q_i$。校正后开局占比用该任务的权重和除以全体权重和。'
          '对步数校正时，每局权重再乘实际执行的步数。单局较长的任务即使只占两成开局，也可能消耗更多仿真步数。'
          '这些是按原始权重的统计，PPO 更新时另有批次归一化。','',
          '| 方法 | 开局占比 | 校正后开局占比 | 步数占比 | 校正后步数占比 | 失败局数 | 其中安全失败 |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for name,_,label,c,f,_ in items:
        rates=' | '.join(f'{f[k][4]:.2%}' for k in ('starts','weighted_starts','steps','weighted_steps'))
        out.append(f"| {name} | {rates} | {c['failures'][4]:,} | {c['safety'][4]:,} |")
    out+=['','在每项任务内改变初态分布也能提高失败收集量。'
          '表中每种方法只训练了一次，收集的失败局数不直接决定最终成功率。'
          '这些历史设置与五项共用一个大库、直接按分类器分数抽样的实验分开统计。','',
          f'[五项流量与计数]({path.name}) · [按开局复核](task_shares.py) · [与训练统计及评测交叉核对](task_share_table.py)']
    if d['cut']>=23:
        out[4:4]=['![RJ45 开局、仿真步数与五库净增幅](taskShare53.png)','',
                  '上图选取任务内均匀和风险分档的两组强度对照，另列长历史方法。'
                  '任务间强度 $\\alpha$ 在首次刷新后生效，设 $s_t$ 为任务 $t$ 各槽平滑失败率开方后的均值，'
                  '抽到该任务的概率为 $(1-\\alpha)/5+\\alpha s_t/\\sum_j s_j$。'
                  '初始阶段仍按每项 20% 抽样。各实验的训练历史会逐渐不同。'
                  '图中数据截至第 23 组。[绘图代码](task_share_plot.py) · [对应数据](share53x23.json)','']
    return '\n'.join(out)


if __name__=='__main__':
    print(table(Path(sys.argv[1]),Path(sys.argv[2])))
