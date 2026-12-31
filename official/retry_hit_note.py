"""Distinguish disappearance of a peak from a peak hidden between action endpoints."""
import sys,json
from hashlib import sha256
from pathlib import Path

NAMES={'all':'合计','first':'第 1 步','to8':'第 2–8 步','to32':'第 9–32 步','later':'第 33 步起'}
GROUPS={'0':'甲','4':'乙'}


def note(folder):
    d=json.loads((folder/'hit127.json').read_bytes())
    for f,h in [('retry127.json',d['analysis']),('retry_hit.py',d['script']),('phase120formal.json',d['phase'])]:
        assert sha256((folder/f).read_bytes()).hexdigest()==h
    arms=d['raw']
    a,b=[arms[k]['all'] for k in GROUPS]
    assert [a['anchors'],b['anchors'],a['passed'],b['passed']]==[314,324,190,202]
    print('# 把超力对到同一个动作，是否只是错过了峰值')
    print()
    print('**大部分从超力变成成功的重试，即便看全过程也没有再越线。** '
          '甲组 190 局里有 168 局、乙组 202 局里有 173 局，所有动作的全部子步都没有超过 50 牛。'
          '能在原来那一步看到中途峰值的分别只有 8 局和 13 局。')
    print()
    print('仍用十万轮动态重开模型和六成推理噪声，五库每遍 102,400 局。甲、乙是两次普通运行。'
          '分别把它们与同一遍完整记录力的运行配对。三遍的初态、噪声序列和判定规则一致。'
          '下表中的两组共享同一遍复测，不能当成两批独立样本。每步为 40 毫秒，复测每 1.25 毫秒读一次。')
    print()
    print('## 先看从超力变成成功的试次')
    print()
    print('| 原组 | 变成功 | 同一步内有峰 | 仅别步有峰 | 整局无峰 | 其中提前结束且无峰 | 无峰且走到原步 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,title in GROUPS.items():
        r=arms[k]['all']
        no=r['passed']-r['passed_with_peak']
        early=r['passed_earlier']-r['passed_cut_peak']
        assert early>=0 and no>=early and r['passed_at_end']==0
        print(f"| {title} | {r['passed']} | {r['passed_at_any']} | {r['passed_with_peak']-r['passed_at_any']} | {no} | {early} | {no-early} |")
    print()
    print('如果担心提前成功缩短了观察时间，去掉这些局再比。复测仍走到原动作且最终成功的，'
          '甲为 166 局，其中 145 局全程无峰。乙为 181 局，其中 154 局全程无峰。')
    print()
    print('## 原来第 t 步动作末超力，复测时发生了什么')
    print()
    print('原组的每次末帧超力都占一行计数，按下面顺序分到互斥的六类。复测未走到第 t 步就先单列，不把缺失当零。'
          '走到之后先查第 t 步末，再查该步其他 31 个子步，再查前后相邻一步，最后查更远的动作。')
    print()
    print('| 原组与时刻 | 原超力 | 未走到 | 同一步末 | 同步仅中途 | 邻步有峰 | 仅远处 | 全程无峰且走到 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k,title in GROUPS.items():
        for g,key in NAMES.items():
            v=arms[k][g]
            p=v['partition']
            assert sum(p.values())==v['anchors']
            print('| '+title+' '+key+f" | {v['anchors']} | "+' | '.join(str(p[i]) for i in ('cut','end','interior','next_to','elsewhere','none'))+' |')
    print()
    print('## 把末帧往前扩展，能覆盖多少原来的超力')
    print()
    print('| 原组 | 走到原步 | 末帧 | 末 4 次 | 末 8 次 | 末 16 次 | 全 32 次 | 任意动作末 | 全局任意一次 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k,title in GROUPS.items():
        r=arms[k]['all']
        print('| '+title+' | '+' | '.join(str(r[i]) for i in ('live','at_end','end_within_5ms','end_within_10ms','end_within_20ms','at_any','terminal','anywhere'))+' |')
    print()
    print('末 4、8、16、32 次是原第 t 步内的读数，分母为走到原步的试次。最右两项查全局，包含提前结束的试次。'
          '这只是给已经记录的轨迹加标记，没有提前停止或重算后续状态。')
    print()
    print('同一动作序号并不保证两次的物体位姿相同。现有证据提示，末帧与峰值的时间差只能解释一部分变化。'
          '剩下的变化还可能来自状态、执行动作和接触本身的差异。这个对照无法证明哪一遍更符合真实物理。')
    print()
    print('[复测统计](hit127.json) · [换次重试](RETRY_RESULT_CN.md)')


if __name__=='__main__':
    note(Path(sys.argv[1]))
