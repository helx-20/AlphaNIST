"""Render the registered adaptive restart comparison and all 45 intervals, in percentage points."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np

CODES=('W','R','A')
NAMES=('按优势选片 W','随机选片 R','常规 A')
POINTS=(113,114,115,116,'six')
WINDOWS=('early','late','full','change','six')
HEADS=('前两点','后两点','四点平均','后两点减前两点','末点六成噪声')
PAIRS=(('W','R'),('W','A'),('R','A'))


def table(header,body):
    print('| '+' | '.join(header)+' |')
    print('| '+' | '.join(['---']+['---:']*(len(header)-1))+' |')
    for row in body:
        assert len(row)==len(header)
        print('| '+' | '.join(map(str,row))+' |')
    print()


def signed(v):
    return f'{v:+.4f}'


def show(d,tasks):
    assert d['trials']==102400 and d['slots']==37530 and d['reps']==5000 and d['seed']==971161
    assert d['family']==45 and len(d['items'])==45 and len(tasks)==5
    assert tuple(d['codes'])==CODES and tuple(d['points'])==POINTS and d['labels']==['success','safety','timeout']
    mat=np.array(d['counts'])
    assert mat.shape==(5,3,3,5) and (mat.sum(1)==20480).all()
    hits=mat.sum(0)[0]
    def fmt(k):
        item=d['items'][k]
        if item['joint'] is None:
            return signed(item['pp'])+'（不可判）'
        a,b=item['joint']
        return signed(item['pp'])+f' [{signed(a)}, {signed(b)}]'
    print('# 动态重开之后，再挑训练片段能否提高成功率\n')
    if d['sustained']:
        text='按优势选片在四点平均和后两点都优于随机选片与常规取数。'
    elif d['better']:
        text='按优势选片的四点平均优于另外两组，后两点未同时达到这一标准。'
    else:
        text='四点平均没有证明按优势选片同时优于随机选片和常规取数。'
    print(f"**{text}** 原噪声四点平均，W 比 R 的成功率差为 {fmt('W_R_success_full')} 个百分点，"
          f"比 A 为 {fmt('W_A_success_full')} 个百分点。方括号是 45 项同时 95% 区间。\n")
    print('三组都从 11.2 万轮同一个策略和优化器继续，初态表与关键度模型相同，保留开熵训练与原判分。'
          '上一次指定的重试若失败，就从更早的地方练，成功则靠近失败时刻，取失败前 2、4 或 8 步。'
          '每轮 W 和 R 都采四份，用其中一份的量训练。W 偏向优势偏离池均值更大的整段，按入选概率修正权重。'
          'R 等概率取，A 只采一份并全部使用。W 与 R 比较选法，两组各自对 A 还包含多采数据的作用。\n')
    print('## 五库成功率\n')
    def rates(j):
        v=hits[:,j]
        if v.ndim==2:v=v.mean(1)
        return [f'{x/1024:.4f}%' for x in v]
    table(['检查点',*NAMES],[[f'{p},000 轮原噪声' if p!='six' else '116,000 轮六成噪声',*rates(j)]
             for j,p in enumerate(POINTS)]+[['原噪声四点平均',*rates(slice(4))]])
    matched=d['require_independent_confirmation']
    if matched:
        print(f'以下组次在单点评测达到 99.9%，仍要用独立初态确认。{matched}\n')
    else:
        print(f'最高单点仍有 {102400-int(hits.max()):,} 次失败。每组每点 102,400 次试验，要达到 99.9% 至多允许 102 次失败。\n')
    print('## 每项差值及同时区间\n')
    print('单位均为百分点。成功率取前组减后组，安全失败率和纯超时率取后组减前组，正值均表示前组改善。'
          '前两点为 113,000 与 114,000 轮，后两点为 115,000 与 116,000 轮。倒数第二列比较组间优势的变化。\n')
    for m,caption in zip(d['labels'],('成功率上升','安全失败率下降','纯超时率下降')):
        table([caption,*HEADS],[[f'{a} 对 {b}',*[fmt(f'{a}_{b}_{m}_{k}') for k in WINDOWS]] for a,b in PAIRS])
    print('## 改善来自哪些任务\n')
    print('以下列出原噪声四点平均每次评测多成功的局数。每个任务每点 20,480 次。分任务仅供解释。\n')
    a=mat[:,0,:,:4].mean(-1)
    table(['任务','W 减 R','W 减 A','R 减 A'],[[name,f'{w-r:+.2f}',f'{w-z:+.2f}',f'{r-z:+.2f}']
                    for name,(w,r,z) in zip([*tasks,'合计'],np.vstack((a,a.sum(0))),strict=True)])
    print('## 采到的失败与进入更新的失败\n')
    rows=[]
    for code,name in zip(CODES,NAMES):
        b=d['training'][code]
        assert b['failed']==b['safety']+b['timeout']
        sel=b.get('selected_failures',b['failed'])
        rows.append([name,f"{b['steps']:,}",f"{b['completed']:,}",f"{b['failed']:,}",f'{sel:,}',
                     f"{100*sel/b['failed']:.2f}%",f"{sel/1048576000*1e6:.1f}"])
    table(['取数','物理步数','结束局数','采到失败','入选失败','占采到失败','每百万入选步失败数'],rows)
    for c in ('W','R'):
        b=d['training'][c]
        x=np.array(b['crossed'])
        picked=x[0,:,1]
        total=x[:,:,1].sum(0)
        assert int(total.sum())==b['failed'] and int(picked.sum())==b['selected_failures']
        print(f"{c} 组从头开始的失败选入 {picked[0]:,}/{total[0]:,}，从存档开始的失败选入 {picked[1]:,}/{total[1]:,}。"
              f"片段入选概率范围 {100*b['q_min']:.3f}% 至 {100*b['q_max']:.3f}%，"
              f"校正后最大权重 {b['weight_max']:.4f}。\n")
    print('入选失败按终止帧所在的片段统计，不代表整局都入选。未入选的轨迹也会影响后续重开与关键度刷新。'
          '概率校正针对当前候选池的固定逐行贡献。训练仍会重新标准化优势，仅凭成功率和入选失败数不能判定完整更新的期望和方差。\n')
    print('## 复算依据\n')
    crit='未定义' if d['critical'] is None else f"{d['critical']:.5f}"
    print('37,530 个初态在库与任务内重抽，保留同一初态的所有重复试次，三组、各轮及两档噪声共用抽签。'
          '每层按抽出的试次计分，25 层等权。重抽 5,000 次，'
          f'种子 971161，联合临界倍数 {crit}。区间只反映评测初态抽样，未覆盖独立重复训练的波动。'
          '六成噪声只改推理时的标准差。对照组结果在设计前已知。\n')
    print('[事前方案](BEND_PLAN_CN.md) · [逐局复算](bend_panel.py) · [统计代码](bend_stats.py) · [汇总](bendResult97.json)')


def main(path):
    d=json.loads((path/'bendResult97.json').read_bytes())
    assert len(d['files'])==8
    for f,h in d['files'].items():
        assert Path(f).name==f and sha256((path/f).read_bytes()).hexdigest()==h
    tasks=json.loads((path/'bendPoint116.json').read_bytes())['tasks']
    show(d,tasks)


if __name__=='__main__':
    main(Path(sys.argv[1]))
