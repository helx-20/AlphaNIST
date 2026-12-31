"""Report all starts, including commands which passed originally."""
import sys,json
from pathlib import Path
from hashlib import sha256

NAMES=['大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45']
ARMS={'a':'A 原时钟','b':'B 缩短预测','c':'C 加密更新','d':'D 同时缩短','e':'E 每步重算'}
TAGS={'end':'动作末','any':'任一次','adjacent':'连续两次'}
PAIR={'da':'D 减 A','ed':'E 减 D','ba':'B 减 A','ca':'C 减 A','interaction':'交互项'}


def num(x):
    return f'{x:,.1f}'.removesuffix('.0')


def delta(r, key):
    item=r['intervals'][key]
    d=item['diff']
    v=item['interval']
    return f'{d:+,.1f} [' + (f'{v[0]:+,.1f}, {v[1]:+,.1f}]' if v else '无波动]')


def note(folder):
    d=json.loads((folder/'rapidForce120formal.json').read_bytes())
    a=d['proof']
    r=d['result']
    assert a['phase']=='formal' and a['n']==r['n']==102400 and r['units']==37530
    assert r['flags']==list(TAGS) and len(a['logs'])==10 and r['count']==10000
    assert a['steps']==32768000 and len(r['intervals'])==15
    assert all(sha256((folder/name).read_bytes()).hexdigest()==a[k] for name,k in [
        ('rapid_replay.py','scan'),('rapid_force_check.py','checker'),('rapid_stats.py','stats')])
    q=r['comparison']
    e='、'.join(num(q[k]['average'][0]) for k in 'ade')
    p='、'.join(num(q[k]['average'][1]) for k in 'ade')
    print('# 五库全部首指令，碰撞更新间隔对超力有多大影响')
    print()
    print(f'在相同的 102,400 条首指令上，碰撞更新间隔和预测时间一起取 10、2.5、1.25 毫秒。'
          f'两次启动的平均值，**动作末超力分别为 {e} 条**，'
          f'**动作内任一次超力分别为 {p} 条**。每格都求解 32 次，每次间隔 1.25 毫秒。')
    print()
    print('只回放十万轮动态重开策略在六成噪声下留存的首动作，没有按原结局筛选。'
          '原规则看第 40 毫秒，任一次和连续两次越线只供分析。全部使用严格大于 50 牛。'
          '本次没有走完后续动作，不能把首步超力的变化换算为整局成功率。')
    print()
    print('## 分开看动作末和动作内')
    print()
    print('前三列计数是两遍平均，后三列是两次启动中判断不同的条数。两遍使用相同的初态和动作。')
    print()
    print('| 设置 | 动作末 | 任一次 | 连续两次 | 末值不同 | 有峰与否不同 | 连续与否不同 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,name in ARMS.items():
        print('| '+name+' | '+' | '.join(num(x) for x in q[k]['average']+q[k]['repeats']['flips'])+' |')
    print()
    print('A 的两项时间均为 10 毫秒。B 只把预测时间缩到 2.5 毫秒，C 只把更新间隔缩到 2.5 毫秒。'
          'D 两项均为 2.5 毫秒，E 两项均为 1.25 毫秒。10、2.5、1.25 毫秒的更新间隔分别对应每个动作重算 4、16、32 次碰撞。')
    print()
    print('## 同一条指令前后怎样变化')
    print()
    print('每格与 A 的同次启动配对，交集、新增和消失都用两遍的平均条数。交集加新增等于新设置的总数，交集加消失等于 A 的总数。')
    print()
    print('| 判断 | 设置 | 两边都越线 | 新增 | 消失 | 净变化 |')
    print('|---|---|---:|---:|---:|---:|')
    for j,tag in enumerate(TAGS.values()):
        for k in 'bcde':
            u=q[k]
            both,add,lost=[(u['first_a'][s][j]+u['second_a'][s][j])/2 for s in ['both','new','lost']]
            assert both+add==u['average'][j] and both+lost==q['a']['average'][j]
            print(f'| {tag} | {k.upper()} | {num(both)} | {num(add)} | {num(lost)} | {add-lost:+,.1f} |')
    print()
    print('## 五组配对比较')
    print()
    print('单位为每 102,400 条首指令的次数差。负数表示过线更少。交互项等于 D 减 B 减 C 加 A，表示一起改变两项时间时比把两个单独效应相加多出多少次。')
    print()
    print('| 比较 | 动作末 | 任一次 | 连续两次 |')
    print('|---|---:|---:|---:|')
    for k,name in PAIR.items():
        print('| '+name+' | '+' | '.join(delta(r,k+'_'+f) for f in TAGS)+' |')
    print()
    print(f"按库、任务分层，37,530 个初态内的重复试次合在一起。计入层内分母的变化，按初态独立翻转影响量符号 10,000 次。"
          f"共 15 项，{r['variable']} 项有波动，95% 同时区间的临界倍数为 {r['critical']:.5f}。"
          '区间只反映这批初态的变化，不能衡量物理模型精度。')
    print()
    print('## 五项任务')
    print()
    print('每任务 20,480 条，每格为两遍平均。')
    print()
    print('| 判断 | 任务 | A | B | C | D | E |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for j,tag in enumerate(TAGS.values()):
        for i,t in enumerate(NAMES):
            print('| '+tag+' | '+t+' | '+' | '.join(num(r['tasks'][k][i][j]) for k in ARMS)+' |')
    print()
    print('## 核对范围')
    print()
    print(f"核过 10 次独立启动、32,768,000 次分道读数。每格复核输入动作、初态、摩擦、求解及重算次数。最后一次读数与原传感器的最大绝对差为 {a['max_abs']:.6g} 牛，过线判定无差异。")
    print()
    print('单独挑选的首步失败样本会放大某些变化。这些首步诊断也没有模型继续行动后的反馈。'
          '与正式评测相比只在隔离副本改变碰撞时钟和补记读数，不据此给失败样本重新打分。')


if __name__=='__main__':
    note(Path(sys.argv[1]))
