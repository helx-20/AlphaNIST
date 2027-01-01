"""Render the same-model evaluation note from checked counts."""
from pathlib import Path
import json,sys

def report(folder):
    p=json.loads((folder/'cleanOrigin132.json').read_bytes())
    assert not p['threshold'] and p['scale']==1 and p['counts'][0]==102400
    b=p['previous']
    old,new=b['all']['old'],b['all']['new']
    n=b['all']['count']
    assert n==102400 and new==p['counts'][1]
    print('# 修正仿真设置后的原噪声基线')
    print()
    print(f'同一份 84,000 轮模型，五库在新设置下成功 {new:,} / {n:,}，成功率 **{new/n:.4%}**。旧设置为 {old/n:.4%}，相差 {(new-old)*100/n:+.4f} 个百分点。这里没有再训练。旧成绩和新成绩不直接混排。')
    print()
    print('## 先看首步排查影响了哪些位置')
    print()
    print('| 对照范围 | 试次 | 旧成功 | 新成功 | 失败转成功 | 成功转失败 | 净变化 |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    for key,label in [('all','五库全部'),('replaced','同任务替换'),('other','沿用原初态'),('identical_batches','整批指纹相同')]:
        d=b[key]
        print(f"| {label} | {d['count']:,} | {d['old']:,} | {d['new']:,} | {d['saved']:,} | {d['lost']:,} | {d['gain']:+,} |")
    print()
    assert sum(z['changed_batches'] for z in b['banks'])==8
    print('两种评测按同库、同轮、同道比较。9 次替换涉及 8 批，原来均首步超力，补抽后均成功。这 9 次换了初态，无法据此判断策略能力变化。最后一行只取其余 32 批，是“沿用原初态”的子集。即便整批初始观测完全相同，仍然有结局互换。')
    print()
    print('求解器模式、内部传感器与运行设备有变化，碰撞顺序未强制排序。此对照只描述两次实测结果，无法单独估计求解器的作用。原噪声是模型自己的八维标准差，仍保留既有的动作限幅。')
    print()
    print('## 失败集中在哪里')
    print()
    print('| 任务 | 成功率 | 总失败 | 超力 | 其他安全失败 | 纯超时 | 成功净变化 |')
    print('| --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    names=['大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45','合计']
    for task,row,d in zip(names,p['tasks']+[p['counts']],b['by_task']+[b['all']],strict=True):
        total,win,force,ab,oob,late,safe,loss=row
        assert ab==0 and oob+force==safe and d['new']==win
        print(f"| {task} | {win/total:.4%} | {loss:,} | {force} | {safe-force} | {late} | {d['gain']:+d} |")
    print()
    raw=p['counts']
    heavy=p['tasks'][0][-1]+p['tasks'][4][-1]
    print(f"超力占全部失败的 {raw[2]/raw[-1]:.2%}。大齿轮与 RJ45 合计 {heavy} 次，占 {heavy/raw[-1]:.2%}。按当前试次数，99.9% 最多允许 102 次失败，距离目标还需净减少 {raw[-1]-102} 次。即使消除这两项任务的全部失败，另三项仍剩 {raw[-1]-heavy} 次。")
    print()
    print('## 怎样复查')
    print()
    print(f"五个库各 20,480 次，按任务等量抽取。全表有 {p['distinct']:,} 个不同初态。每批 2,560 道，步数上限 375。先判安全失败，超力与越界同时出现只计入超力。没有安全失败且成功标志为真才算成功，其余须有超时标志。表中未检出超力与越界同次触发。")
    print()
    print('[新旧原件摘要与交叉计数](cleanOrigin132.json) · [配对复算](clean_origin.py) · [五库检查](clean_panel.py) · [初态检查](screen130.json) · [抽样方法](CLEAN_ROWS_PILOT_CN.md)')


if __name__=='__main__':report(Path(sys.argv[1]))
