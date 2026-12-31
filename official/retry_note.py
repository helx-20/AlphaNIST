"""Report trial stability, preserving original scoring across all comparisons."""
from pathlib import Path
import sys,json
from hashlib import sha256

NAMES=['大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45']
TITLES={'terminal':'末帧超力','transient':'成功，有峰','clear':'成功，无峰','reference':'无峰组按有峰组构成折算'}
ROWS={'same_terminal':'末帧超力后，同噪声再超力','other_terminal':'末帧超力后，换试次再超力',
      'same_minus_other':'再超力率，同噪声减换试次','other_transient':'有峰成功后，换试次超力',
      'other_reference':'无峰对照折算后，换试次超力','same_lift':'有峰减无峰，同噪声超力率',
      'other_lift':'有峰减无峰，换试次超力率','other_transient_failure':'有峰成功后，换试次失败',
      'other_failure_lift':'有峰减无峰，换试次失败率','peak_repeat_lift':'有峰减无峰，换试次再出现峰值'}


def show(z):
    a,b=z['joint']
    return f"{100*z['value']:.3f} [{100*a:.3f}, {100*b:.3f}]"


def note(folder):
    d=json.loads((folder/'retry127.json').read_bytes())
    for f,h in {**d['inputs'],'retry_stats.py':d['stats'],'retry_audit.py':d['script']}.items():
        assert sha256((folder/f).read_bytes()).hexdigest()==h
    r=d['replays']['n']
    a=r['forward'][0]
    b=r['reverse'][0]
    same=d['fixed_command']['repeats']
    u=d['primary']
    e=u['intervals']
    assert u['clusters']==29147 and u['strata']==250 and set(e)==set(ROWS)
    assert a['force']==a['again']+a['success']+a['other'] and a['again']==b['again']
    assert [a['force'],a['again'],b['force']]==[321,126,328]
    assert same['both'][0]==39 and same['lost'][0]==0 and same['new'][0]==1
    print('# 动作末超力能不能复现，中途有过峰值对下一局有多大提示')
    print()
    print('**首步通常可以复现。晚期的超力，大多不会在整局重跑中复现。** 同一模型、同一批起点、同一串动作噪声，'
          '原设置两遍有 321 和 328 局在动作末超力，交集只有 126 局。第 33 步以后超力的 133 局里，下一遍只有 5 局再次超力。')
    print()
    print('**中途有峰的成功局值得保留记录。** 同一初态换一次尝试后，原规则超力率为 '
          f"{100*e['other_transient']['value']:.2f}%，同库、同任务、相近关键度的无峰成功对照为 "
          f"{100*e['other_reference']['value']:.2f}%。提示下一局风险和判本局失败是两件事。")
    print()
    print('## 同一条首指令与整局重跑')
    print()
    print('用十万轮动态重开模型、六成推理噪声。每局按原规则，在每个 40 毫秒动作结束时检查接触力是否严格超过 50 牛。'
          '在隔离诊断中每 1.25 毫秒多读一次力，读数只用作历史标记。全部结果来自已存的五库记录，未改训练和正式评测。')
    print()
    print('固定第一条指令单独重放，两次分别有 39、40 条在第 40 毫秒超力，39 条重合。'
          '完整闭环另起进程，每库两遍使用同一块卡，开局、首动作和动作噪声核过。后续指令根据各自状态重新计算。'
          '下面按第一遍发生超力的步数划行。再次超力可以在任意一步发生。')
    print()
    print('| 第一遍超力时刻 | 原局数 | 再次超力 | 其中同一步 | 变成成功 | 再超力率 |')
    print('|---|---:|---:|---:|---:|---:|')
    for key,q in zip(['合计','第 1 步','第 2–8 步','第 9–32 步','第 33 步起'],r['forward'],strict=True):
        print(f"| {key} | {q['force']} | {q['again']} | {q['same_time']} | {q['success']} | {100*q['again']/q['force']:.1f}% |")
    print()
    print('两遍共 102,400 对。195 局由超力转为成功，同时 202 局由成功变为超力。若把全部未超力试次也算进一致率，'
          '能得到 99.61%，这会掩盖超力集合本身的变化。换个方向，以第二遍超力为分母，重合率同样只有 126/328。')
    print()
    print('在第一遍超力的 321 局里，只有 80 对直到较早的结束时刻，实际下发的全部动作仍逐位相同，其中 77 对都超力。'
          '这个子集集中在前八步，且按事后动作是否相同挑选。不能用 77/80 推断任意晚期状态固定动作后的复现率。')
    print()
    print('| 求解设置 | 第一遍超力 | 第二遍超力 | 两遍都超力 | 其中同一步 | 第 33 步起再超力 |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,label in [('n','原设置'),('s','仅跳过内部传感'),('d','另启用求解器重复')]:
        z=d['replays'][k]
        q=z['forward'][0]
        t=z['forward'][-1]
        print(f"| {label} | {q['force']} | {z['reverse'][0]['force']} | {q['again']} | {q['same_time']} | {t['again']}/{t['force']} |")
    print()
    print('第二行只跳过 MuJoCo 的内部传感阶段，第三行在第二行基础上启用求解器重复。三组都读取任务的接触力，碰撞检测顺序保持默认。')
    print()
    print('## 在同一批可重复初态上比较两种重试')
    print()
    print('前表用两遍闭环重放。下表另用一遍完整记录 32 次读数的试次作历史，配对两遍相同噪声的普通重放，'
          '三遍均用原求解设置。历史共 102,400 次，37,530 个不同初态。去掉只抽到一次的 8,383 个初态，'
          '余 29,147 个初态，94,017 个历史试次。原末帧超力 314 次，其中 294 次有别的试次可比。')
    print()
    print('同噪声取对应两遍重放的结局平均。换试次按同库同初态找其他道次，剔除本次和它的两个副本，先平均所有其他试次的结果，'
          '再让每个历史试次占一份。每次首步的高斯向量互不重复。换试次也换了道次与并行环境，差值不能全部归因于噪声。')
    print()
    print('| 历史 | 可比试次 | 涉及初态 | 同噪声超力率 | 换次超力率 | 换次失败率 | 换次有峰率 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,label in TITLES.items():
        v=u['matched'][k]
        z=d['description']['repeat'].get(k)
        counts=f"{z['n']:,} | {z['starts']:,}" if z else '折算 | 折算'
        print('| '+label+' | '+counts+' | '+' | '.join(f'{100*v[j]:.3f}%' for j in (0,2,3,4))+' |')
    print()
    print('同一初态可能有多种历史，初态数不能直接相加。其余失败未列入表内，共 '
          f"{d['description']['repeat']['other']['n']} 次。换次有峰包括正式超力，用另一次的 32 个读数逐动作判断。"
          '按库、任务和冻结关键度的十分位分层，让无峰成功组各层比重与有峰成功组相同。关键度在不同初态上划档，并列不拆。')
    print()
    print('## 有峰提示的是哪一种风险')
    print()
    print('| 历史为有峰成功 | 可比试次 | 换次超力率 | 换次总失败率 | 换次有峰率 |')
    print('|---|---:|---:|---:|---:|')
    for k,z in zip(NAMES,d['description']['repeat']['transient']['tasks'],strict=True):
        print('| '+k+f" | {z['anchors']} | "+' | '.join(f"{100*x/z['anchors']:.2f}%" for x in z['totals'][2:5])+' |')
    print()
    print('下表给十项同时 95% 区间。单项率用百分数，差值用百分点。主表的换次超力与总失败使用两遍普通重放。复核列改为使用另一试次带有 32 个读数的那一遍。'
          '两列共用初态和部分记录。每列分别按 250 层在层内整初态重抽 10,000 次，临界倍数为 '
          f"{u['critical']:.4f}、{d['sensitivity']['critical']:.4f}。每次都重新按有峰组构成折算无峰组。")
    print()
    print('| 指标 | 主表 | 换次改用记录全程力的一遍 |')
    print('|---|---:|---:|')
    for k,label in ROWS.items():
        print(f"| {label} | {show(e[k])} | {show(d['sensitivity']['intervals'][k])} |")
    print()
    print('## 对抽样的含义')
    print()
    print('相近关键度中，有峰成功组更容易再次有峰，也更容易在动作末超力。但它下一次的总失败率只有约 1.82%。'
          '训练库独立检验中，给连续越线的成功初态双倍分数，每万抽多遇到约 2.62 次原失败，回权后失败率估计方差未分出下降。'
          '保留成功标签，单独记录峰值更合适。不要把这项关联换算成梯度方差下降或模型成功率提升。')
    print()
    print('分档未消除档内风险、动作次数和姿态差异。这里统计的是复现和风险关联，没有把后期超力判作仿真故障。'
          '区间固定模型、风险分档和已见试次，未包含重训与整批重跑带来的额外变化。')
    print()
    print('[同噪声重放](retry127.json) · [首指令](RAPID_FORCE_RESULT_CN.md) · [训练库复访](PEAK_MULTIPLIER_RESULT_CN.md)')


if __name__=='__main__':
    note(Path(sys.argv[1]))
