"""Render a matched training-duration comparison; endpoints are always paired with their own parents."""
import json
import sys
from pathlib import Path

from duration_panel import ARMS,END,STAGES,label,contrasts,schedule
from fixed_five import STAMP,TASKS
from state_risk import digest

TITLE={'plain':'更新风险，不分裂','tree':'更新风险，加分裂','flat':'均匀 PPO'}


def interval(x):
    return f'[{x[0]:+.4f}, {x[1]:+.4f}]'


def render(root,group,k):
    methods={'all':list(ARMS),'pair':list(ARMS[:2])}.get(group,[group])
    file=f'duration{group}{k}.json'
    data=json.loads((root/file).read_bytes())
    assert data['manifest']==STAMP and data['tasks']==list(TASKS)
    assert data['arms']==methods and data['last']==k and data['bootstrap']==5000
    assert data['trials']==102400 and data['slots']==37530
    assert all(digest(root/f)==h for f,h in data['inputs'].items())
    rows=data['comparisons']
    assert {n:x['terms'] for n,x in rows.items()}==contrasts(methods,k)
    totals=data['by_task']
    ends=[t for t in END if t<=k]
    def count(m,a):
        return sum(totals[label(m,a)]['clean'])
    def change(m,kind,a):
        return rows[f'{m}_{kind}_{a}']
    def delta(m,kind,a):
        return change(m,kind,a)['net']['clean']
    def number(n):
        return f'{n:,} / {n/1024:.3f}%'
    def output(header,*cols):
        lines.extend(['', '| '+' | '.join((header,*cols))+' |', '|---'+'|---:'*len(cols)+'|'])
    def row(*fields):
        lines.append('| '+' | '.join(map(str,fields))+' |')
    last,prior=ends[-1],ends[-2]
    lines=[f'# 多训练一段后，关熵终点提高了多少？','',
           f'对比第 {prior*1000:,} 和 {last*1000:,} 轮，两次都在最后 1,000 轮关熵。每个检查点使用同一套五库，共 102,400 局。']
    for m in methods:
        end=delta(m,'end',last)
        op=delta(m,'open',last)
        cd=delta(m,'cool_change',last)
        assert op+cd==end==count(m,last)-count(m,prior)
        lines.append(f"- {TITLE[m]}的终点从 {count(m,prior)/1024:.3f}% 到 {count(m,last)/1024:.3f}%，净差 **{end:+,} 局**。关熵前相差 {op:+,} 局，最后千轮带来的增量相差 {cd:+,} 局。")
    lines.extend(['','只比较每种方法各自的一条训练路径，不能据此判定哪一轮起不再有提升。开熵阶段从上一次关熵前的检查点继续，上一轮的关熵终点单独保留。每次续训都重启仿真，保留策略、优化器和当时的抽样配置。','',
                  '## 每次收尾前后','',
                  '开熵阶段的最后一个检查点和随后关熵 1,000 轮的终点来自同一次训练。收尾变化还包含继续训练 1,000 轮的影响，不能全部解释成熵系数的效果。'])
    output('训练方式','轮次（千轮）','关熵前成功局数与成功率','关熵后成功局数与成功率','收尾净差（局）','95% 区间（百分点）')
    for m in methods:
        for a in ends:
            v=change(m,'cool',a)
            assert count(m,a)-count(m,a-1)==v['net']['clean']
            row(TITLE[m],f'{a-1}→{a}',number(count(m,a-1)),number(count(m,a)),f"{v['net']['clean']:+,}",interval(v['interval']))
    lines.extend(['','## 随训练时长变化','',
                  '终点净差 = 关熵前净差 + 两次收尾增量之差。每千轮数字是该区间内的平均变化，用于比较不同长度的阶段。'])
    output('训练方式','比较','轮次（千轮）','净差（局）','净差（百分点）','每千轮（百分点）','95% 单项区间（百分点）','95% 同时区间（百分点）')
    for m in methods:
        for a,b in zip(ends[1:],ends):
            for kind,caption,window in [('end','关熵终点',f'{b}→{a}'),('open','关熵前',f'{b-1}→{a-1}'),
                                        ('cool_change','收尾增量之差',f'{b}→{a}')]:
                v=change(m,kind,a)
                row(TITLE[m],caption,window,f"{v['net']['clean']:+,}",f"{v['pp']:+.4f}",
                    f"{v['per_1000_pp']:+.4f}" if 'per_1000_pp' in v else '—',
                    interval(v['interval']),interval(v['simultaneous']) if 'simultaneous' in v else '—')
    lines.extend(['','## 等长开熵区间','',
                  '每行都跨 4,000 轮。第 60,000 轮起算的第一段略过重启后的前 2,000 轮。下一段从第 64,000 轮的策略重新启动仿真，前后两段的环境状态没有连续保留。'])
    output('训练方式','轮次（千轮）','成功局数变化','每千轮（百分点）','区间总变化的 95% 区间（百分点）')
    for m in methods:
        for a in ends[1:]:
            v=change(m,'four',a)
            row(TITLE[m],f'{a-5}→{a-1}',f"{count(m,a-5):,} → {count(m,a-1):,}（{v['net']['clean']:+,}）",
                f"{v['per_1000_pp']:+.4f}",interval(v['interval']))
        if k==69:
            v=change(m,'four_change',69)
            row(TITLE[m],'后一段减前一段',f"{v['net']['clean']:+,}",f"{v['pp']/4:+.4f}",interval(v['interval']))
    if k>=69:
        lines.extend(['','## 是否只从中间低点回升？','',
                      '这里的 65,000 轮是延训中仍开熵的检查点。把最初千轮和其后三千轮分开看，再直接比较 60,000 和 68,000 轮，可减少只看一个中间点带来的误判。'])
        output('训练方式','开熵轮次（千轮）','成功局数变化','净差（局）','单项 95% 区间（百分点）')
        for m in methods:
            for kind,a,b in [('early',64,'open65'),('late','open65',68),('eight',60,68)]:
                v=change(m,kind,69)
                row(TITLE[m],f'{a}→{b}'.replace('open',''),f'{count(m,a):,} → {count(m,b):,}',
                    f"{v['net']['clean']:+,}",interval(v['interval']))
    if group=='all':
        lines.extend(['','## 关熵终点相对均匀 PPO 的优势','',
                      '差距变化 = 当前终点相对均匀组的差值 − 上次终点相对均匀组的差值。正数表示相对改善。'])
        output('训练方式','轮次（千轮）','多成功（局）','95% 单项区间（百分点）','差距变化（局）','变化的 95% 同时区间（百分点）')
        for m in methods[:2]:
            for a in ends:
                v=change(m,'gap',a)
                c=change(m,'gap_change',a) if a>59 else None
                assert count(m,a)-count('flat',a)==v['net']['clean']
                row(TITLE[m],a,f"{v['net']['clean']:+,}",interval(v['interval']),f"{c['net']['clean']:+,}" if c else '—',
                    interval(c['simultaneous']) if c else '—')
    lines.extend(['','## 终点变化来自哪些任务和失败类型？','',
                  '任务列是成功局数净差。安全失败和纯超时列为各自局数的变化，负数表示失败减少。'])
    assert list(TASKS)==['gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45']
    output('训练方式','轮次（千轮）','大齿轮','16 毫米插销','12 毫米插销','8 毫米插杆','RJ45','安全失败','纯超时','100 步内成功')
    for m in methods:
        for a,b in zip(ends[1:],ends):
            v=change(m,'end',a)
            row(TITLE[m],f'{b}→{a}',*[f'{z:+,}' for z in v['clean_by_task']],
                *[f"{v['net'][s]:+,}" for s in ('safety','timeout','by100')])
    family={'open':'关熵前','end':'关熵终点','gap_change':'相对均匀组的差距变化'}
    widths='、'.join(f"{family[g]} {len(x['labels'])} 项" for g,x in data['groups'].items())
    lines.extend(['','## 如何读这些区间','',
        f'五张表共有 37,530 个不同初态槽。按表和任务分层，以初态槽为单位配对重抽 5,000 次。同一槽的所有重复局、所有检查点共用抽样结果。单项区间取 2.5% 和 97.5% 分位数。同时区间分组计算，分别覆盖{widths}。每组取重抽差值相对观测值的最大绝对偏离的 95% 分位数作为半宽。','',
        '所有方法在相同的五张测试表上独立执行新策略，使用随机动作、0.9 倍限幅和 15 秒时限，剔除整局求解故障。每项任务各 20,480 局。五库已多次用于开发，这些区间不包含训练随机性，也没有对根据曲线决定延训的过程做校正。官方自适应 PPO 全程开熵，在[独立曲线](SPAN_EVAL_CN.md)中列出。','',
        f'[逐项数字与来源摘要]({file}) · [复算程序](duration_panel.py) · [边界测试](test_duration_panel.py)'])
    return '\n'.join(lines)


if __name__=='__main__':
    print(render(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])))
