"""Finite-sample hindsight limits. The renderer checks source bindings and all nested bounds."""
from pathlib import Path
import sys,json
from hashlib import sha256
from hundred_floor import pool

TASKS=('大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45')


def read(root,a,scaled):
    path=root/('hundredFloor'+str(a)+('s' if scaled else 'n')+'.json')
    d=json.loads(path.read_bytes())
    assert d['end']==a and d['scale']==(.6 if scaled else 1)
    assert d['groups']==['P','M','MR'] and d['trials']==102400
    for f,h in d['inputs'].items():
        assert sha256((root/f).read_bytes()).hexdigest()==h
    assert d['together']==pool(d['per_task'])
    return path.name,d


def table(d):
    z=d['together']
    print('| 千轮 | 原库 | 加一倍 | 加一倍并重开 | 同次全败 | 仅测一次的槽贡献 | 槽内打乱期望 | 每点每槽选一组 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for i,a in enumerate(d['ages']):
        row=z['loss'][i]
        print(f"| {a} | {row[0]:,} | {row[1]:,} | {row[2]:,} | {z['common'][i]} | {z['common_one'][i]} | {z['shuffled'][i]:.2f} | {z['per_slot'][i]} |")


def render(d,name):
    scaled=d['scale']==.6
    z=d['together']
    n=len(d['ages'])
    label=f"{d['end']} 千轮六成噪声" if scaled else f"{d['ages'][0]}–{d['end']} 千轮原噪声"
    print(f'# 三组在同一批试次上还剩哪些共同失败？{label}\n')
    assert z['slots']==37530 and z['single']==8383 and n==(1 if scaled else 4)
    assert sum(z['common'])<=sum(z['per_slot'])<=z['fixed']<=d['one_per_task']<=d['one_for_all']
    print(f"在这批记录上，固定表现最好的一组，平均每点失败 **{d['one_for_all']/n:.2f}** 局。"
          f"即使事后知道每个初态对应的全部结果，允许每个初态选一组，也至少还会失败 **{z['fixed']/n:.2f}** 局。"
          f"若每次试验都能事后单独选，平均还剩 **{sum(z['common'])/n:.2f}** 局。")
    print('\n这些数只是三份现有结果的交集与计数下限。真实起步时看不到未来成败，换数据重新训练也可能解决三组都失败的情况。不能用它们给新策略的表现设上限。\n')
    print('## 选择范围与代价\n')
    print('每个检查点在五个评测库上共 102,400 局，覆盖 37,530 个初态槽。P 用原库，M 将训练初态的份数加一倍，MR 还允许从安全失败前八步重开。三组评测都从原始初态开始。每行列出按指定规则事后能得到的最低失败数。\n')
    print('| 允许更换组别的粒度 | 平均每点失败 | 距每点 102 局的差 |')
    print('|---|---:|---:|')
    rows=[('整段选一组',d['one_for_all']),('每个任务选一组',d['one_per_task']),('每个初态槽选一组',z['fixed'])]
    if not scaled:
        rows.append(('每个初态槽每个检查点选一组',sum(z['per_slot'])))
    rows.append(('每次试验单独选一组',sum(z['common'])))
    for title,t in rows:
        print(f'| {title} | {t/n:.2f} | {t/n-102:+.2f} |')
    if not scaled:
        print(f"\n在 {d['trials']:,} 个试次中，有 {z['again'][4]} 个试次在三组、四个检查点共 12 次评测中全部失败。"
              f"它们占同次全败记录的 {100*4*z['again'][4]/sum(z['common']):.1f}%。前后检查点有共同训练历史。")
    print('\n## 同一次试验，还是同一个初态？\n')
    table(d)
    print('\n同次按库、任务、初态、道号与位置配对。打乱时在同槽同点内独立重排三组的道号，保持每组失败数不变。仅测一次的槽不受打乱影响，其贡献已包含在同次全败中。\n')
    print('| 任务 | 同次全败 | 槽内打乱期望 | 每点每槽选一组 | 每槽固定一组 |')
    print('|---|---:|---:|---:|---:|')
    for task,t in zip(TASKS,d['per_task'],strict=True):
        print(f"| {task} | {sum(t['common'])/n:.2f} | {sum(t['shuffled'])/n:.2f} | {sum(t['per_slot'])/n:.2f} | {t['fixed']/n:.2f} |")
    print('\n## 为什么这些下限成立\n')
    print('同一槽同一点测 $n$ 次，三组各有 $f_1,f_2,f_3$ 次失败。仅看这一个槽，任何一组选出的结果至少失败 $\\min_j f_j$ 次，事后选择最少的一组可取等。'
          '若每次都能换组，只留下三组共同失败的试次。独立打乱时，每一位置三组全败的概率为 $(f_1/n)(f_2/n)(f_3/n)$，相加得 $f_1 f_2 f_3/n^2$。'
          '若要在多个检查点共用一组选法，就先对每组求和再取最小值。允许分别选择的总失败数不会高于要求共用一组的最小值。这条关系同样适用于从槽合并到任务、从任务合并到全库。')
    print(f'\n[逐项计数]({name}) · [复算程序](hundred_floor.py) · [长训方案](LONG_RUN_CN.md)')


if __name__=='__main__':
    root,a,s=sys.argv[1:]
    assert s in ('0','1')
    name,d=read(Path(root),int(a),s=='1')
    render(d,name)
