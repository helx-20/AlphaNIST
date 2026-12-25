"""Render task means, trends and later changes without revising registered training claims."""
import sys,json
from pathlib import Path
from sprint_tasks import check,GROUPS,OUTCOMES,METRICS,digest
import numpy as np
from sprint_note import HEADS

NAMES=dict(zip(GROUPS,[*HEADS,'两种销等权','两种销等权减 RJ45','五项等权'],strict=True))
ORDER=('pins','rj45','pins_minus_rj45','pin16','pin12','gear','rod','overall')


def render(d):
    q=d['items']
    def cell(task,name,metric):
        z=q[f'{task}_{name}_{metric}']
        a=z['joint']
        ci=f'[{a[0]:+.4f}, {a[1]:+.4f}]' if a is not None else '未判定'
        return f"{z['pp']:+.4f} {ci}"
    def result(k):
        a=q[k+'_clean_mean']['joint']
        return '平均领先' if a and a[0]>0 else '平均落后' if a and a[1]<0 else '平均差未分出方向'
    print('# 哪些任务在新版分裂后受益\n')
    print(f"**两种销合看，{result('pins')}。RJ45 {result('rj45')}。**"
          '表里先看两种销自己相对不分裂的成功率，再看它们与 RJ45 的差。两销相对变化更好时，也可能两边都落后。\n')
    print('第 73,000–80,000 轮，原风险重采样加新版分裂，减去同轮仅做原风险重采样。'
          '这个拆分是在看到前七点之后增加的，沿用两组的原生动作噪声。'
          '第 72,000 轮的[冻结梯度分解](TASK_CREDIT_CN.md)中，16 mm 销与 12 mm 销贡献的节省较多，RJ45 承担的成本较多。'
          '冻结时每卡最多 32 个副本，实训最多 40 个，开局表还会改变。这里检查方向能否对应，无法判定学得快慢由方差差异造成。\n')
    print('## 四点平均的前后变化\n')
    print('每项任务每个点测 20,480 局，先算分任务成功率差，再做等权平均。列中数字为百分点。')
    print('\n|任务|前四点平均|后四点平均|后四点减前四点|八点平均|')
    print('|---|---:|---:|---:|---:|')
    for task in ORDER:
        gap=q[task+'_clean_shift']['pp']
        mid=q[task+'_clean_mean']['pp']
        print(f'|{NAMES[task]}|{mid-gap/2:+.4f}|{mid+gap/2:+.4f}|{gap:+.4f}|{mid:+.4f}|')
    print('\n## 含同时区间的三类结局\n')
    print('每个检查点，成功、安全失败、纯超时三类差相加为零。成功差为正有利，两类失败差为负有利。'
          '平均和分段差单位为百分点，带截距的斜率差为每千轮百分点，不含共同起点。\n')
    for key,title in zip(OUTCOMES,('成功','安全失败','纯超时'),strict=True):
        print(f'### {title}\n')
        print('|任务|八点平均|每千轮斜率|后四点减前四点|')
        print('|---|---:|---:|---:|')
        for task in ORDER:
            print('|'+NAMES[task]+'|'+'|'.join(cell(task,key,k) for k in METRICS)+'|')
        print()
    print('## 按轮查看净成功局数\n')
    print('|千轮|'+'|'.join(HEADS)+'|合计|')
    print('|---:|---:|---:|---:|---:|---:|---:|')
    for j,row in enumerate(np.asarray(d['counts'])[:,0].T,73):
        print(f'|{j}|'+'|'.join(f'{k:+,}' for k in [*row,row.sum()])+'|')
    print(f"\n各测试库各任务内按初态槽配对重抽 5,000 次，37,530 个不同槽，同槽所有局和轮次一起抽。"
          f"八个任务或组合、三种结局、三项量共 72 项，用最大绝对标准化偏差给同时 95% 区间，临界倍数 {d['critical']:.5f}。"
          '分母用每次抽中的实际局数，各测试库和任务等权。五项等权的成功差和标准误逐项核回主表。'
          '主表用独立的 47 项判据，结论保持原样。两组各训一次，区间不覆盖选择偏差或训练波动。')
    print('\n[八点主结果](SPRINT_RESULT_CN.md) · [四类结局互转](SPRINT_TIMING_CN.md) · [分任务计算](sprint_tasks.py) · [计数和区间](sprintTasks80.json)')


def run(root):
    f=root/'sprintFull80.json'
    d=json.loads((root/'sprintTasks80.json').read_bytes())
    assert d['source']==digest(f)
    check(d,json.loads(f.read_bytes()))
    render(d)


if __name__=='__main__':
    run(Path(sys.argv[1]))
