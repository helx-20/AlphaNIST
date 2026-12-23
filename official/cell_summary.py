"""Render a descriptive summary from the retained cell contrasts."""
import hashlib
import json

from long_memory import TAGS,TASKS,ROOT,signed

KEYS=('confirmHistory45','confirmMemory53','confirmRepeat53')
LABELS=('300 次','900 次首次','900 次追加')
FOCUS=30


def display(x):
    return f'{x:+.4f}'


def interval(row,key):
    lo,hi=row[key]
    assert lo<=row['contribution']['pp']<=hi
    return f'[{display(lo)}, {display(hi)}]'


def checked(root):
    out=json.loads((root/'memoryCells53.json').read_text())
    assert tuple(out)==KEYS
    for k in KEYS:
        v=out[k]
        for field,ext in [('source','.json'),('cells','Cells.json')]:
            assert hashlib.sha256((root/(k+ext)).read_bytes()).hexdigest()==v[field]
        source=json.loads((root/(k+'Cells.json')).read_text())
        assert len(v['rows'])==35 and v['pairs']==source['pairs']
        assert v['radius975']>=v['radius']>0
        for i,row in enumerate(v['rows']):
            s=source['cells'][i]
            assert row['key']==i and row['net']==s['net'] and row['trials']==2*s['trials']
            assert abs(row['contribution']['pp']-sum(row['net'])*100/163840)<1e-10
            assert row['task']==source['task_names'][i%5] and row['tag']==source['tags'][i//5]
        assert sum(r['trials'] for r in v['rows'])==163840
        for a in ('c1','m1','c2','m2'):
            for field in ('step_share','draw_share'):
                assert abs(sum(r['training'][a][field] for r in v['rows'])-1)<1e-12
    return [out[k] for k in KEYS]


def render(root=ROOT):
    rounds=checked(root)
    assert [v['rows'][FOCUS]['net'] for v in rounds]==[[-29,-10],[26,25],[11,34]]
    positive=[i for i in range(35) if all(min(v['rows'][i]['net'])>0 for v in rounds[1:])]
    assert positive==[FOCUS]
    lines=['# 开局抽样的收益集中在哪些初态','',
        '在 35 种任务和开局类型组合里，只有**大齿轮、接近抓取**在 900 次半衰期的两轮试验中，四对训练种子都比普通 PPO 多成功。首次为 +26、+25，追加为 +11、+34。如果同时考虑查过的 35 种组合和两轮试验，两轮区间都包含零。','',
        '这里从已知结果中寻找线索。五任务成功率的判定仍按[首次试验和追加复现](LONG_MEMORY.md)分别报告。300 次半衰期使用另外的种子和测试库，只作为参照。','',
        '## 大齿轮接近抓取对总体的贡献','',
        '正数表示多成功。贡献用两对净增总和除以全部 163,840 局，单位为百分点。最后两列依次给出同一轮 35 格同时覆盖 95% 和 97.5% 的自助法区间。为同时查看 900 次的两轮结果，每轮留出 2.5% 误差。','',
        '| 半衰期 | 本格每对局数 | 第一对 | 第二对 | 总体贡献 | 轮内 95% | 轮内 97.5% |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for label,v in zip(LABELS,rounds):
        r=v['rows'][FOCUS]
        lines.append('| '+' | '.join((label,f"{r['trials']//2:,}",*map(signed,r['net']),
            display(r['contribution']['pp']),interval(r,'band'),interval(r,'band975')))+' |')
    lines+=['','## 多分配训练步数能解释这一格的变化吗','',
        '六对训练里，该组合得到的模拟步数都增加了。300 次半衰期两对的成功数都下降，900 次的四对都上升。单靠增加步数不能解释方向。抽样会改变每个组合内部哪些初态更常出现，训练轨迹也会随之改变。','',
        '每项按普通 PPO → 历史抽样排列。每组共 262,144,000 步。开局份额按发出的初态数计算，含结束边界已重置的初态。失败系数和按每卡每批归一化后的 PPO 损失权重计算，仅计失败终止步，每轮计一次。有效样本量为这些系数之和的平方除以平方和，只描述权重集中程度。','',
        '| 半衰期 | 训练种子 | 开局份额 | 步数份额 | 训练失败 | 失败系数和 | 有效样本量 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for label,v in zip(LABELS,rounds):
        a=v['rows'][FOCUS]['training']
        for j,s in enumerate(v['pairs'],1):
            def change(k):
                b=[a[f'{m}{j}'][k] for m in ('c','m')]
                return ' → '.join(f'{p:.3%}' if k.endswith('share') else f'{p:,.0f}' for p in b)
            cols=[change(k) for k in ('draw_share','step_share','failures','mass','ess')]
            lines.append('| '+' | '.join([label,f'{s}/{s+1}',*cols])+' |')
    lines+=['','## 全部 35 种组合的净增成功局数','',
        '每列按第一对、第二对显示。同一轮在四个测试库中按任务分层，每层整槽有放回重抽 5,000 次。共用同一个槽的所有评测和两对训练始终一同抽取。每次按重抽后该层的总局数归一，各库和各任务等权。用 35 项贡献偏差绝对值的最大值取分位数，得到上表的同时区间。区间不含训练波动，也未校正开发阶段的选参。','',
        '| 任务 | 开局 | 300 次 | 900 次首次 | 900 次追加 |',
        '|---|---|---:|---:|---:|']
    for i in range(35):
        cells=['、'.join(map(signed,v['rows'][i]['net'])) for v in rounds]
        lines.append('| '+' | '.join([TASKS[i%5],TAGS[i//5],*cells])+' |')
    return '\n'.join(lines+['','[逐格数据](memoryCells53.json) · [训练份额与记录核验](memory_cells.py) · [配对重抽](tag_contribution.py) · [同种子对照设计](DECAY.md)',''])


if __name__=='__main__':
    print(render(),end='')
