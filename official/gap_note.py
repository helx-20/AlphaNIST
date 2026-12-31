"""Keep original outcomes separate from isolated clock comparisons."""
from pathlib import Path
import hashlib,json,sys

LABELS={'varied':'原首步超力，同初态有成功','always':'反复超力的初态','same_slot_success':'同初态的原成功'}
CELLS='abcd'
CLOCKS=['10 / 10','10 / 2.5','2.5 / 10','2.5 / 2.5']


def times(i):
    return CLOCKS[CELLS.index(i)]


def note(root):
    a=json.loads((root/'gapSummary120.json').read_bytes())
    source=root/'gap120formal.json'
    assert a['source']==hashlib.sha256(source.read_bytes()).hexdigest()
    b=json.loads(source.read_bytes())
    assert len(b['logs'])==8 and len(set(v['proof']['input'] for v in b['logs'].values()))==1
    assert all(v['proof']['commands']==64 and v['proof']['active']==5120 for v in b['logs'].values())
    print('# 首步超力对碰撞更新频率和预测时间的敏感性')
    print()
    d=a['groups']['varied']
    print('固定 20 个初态、64 条首指令，做了 8 次独立启动。每次按原位、坐标对齐、平移和重复等 10 种条件在八条仿真道执行，核对 5,120 次首步。主表的 26 条指令来自原来首步超力、同一初态也成功过的记录。固定相对位置后，每个设置每遍共 208 次。')
    print()
    c=d['change']
    print(f"从碰撞每 10 毫秒更新、预测未来 10 毫秒，同时改到 2.5 毫秒，主表两遍平均每 208 次的过线数变化 **{c['net']:+g} 次**。按两种改动顺序取平均，单独缩短预测时间对应 **{c['shorten']:+g} 次**，单独加密碰撞更新对应 **{c['faster']:+g} 次**。")
    print()
    def hits(k):
        q=d['cells'][k]['repeat']
        return .5*(q['first']+q['second'])
    print(f"两项会相互影响。更新间隔仍是 10 毫秒时，单独缩短预测时间，平均过线数从 {hits('a'):g} 变成 {hits('b'):g}。更新已经加密以后，同样缩短预测时间则从 {hits('c'):g} 变成 {hits('d'):g}。因此不能把上面的分摊当成两项各自恒定的效果。")
    print()
    counts=[a['groups']['always']['cells'][k]['repeat'][v] for k in CELLS for v in ('first','second')]
    assert counts==[72]*8
    print('另有 9 条来自反复超力初态的指令，四种设置各跑两遍，每遍 72 次都超过 50 牛。这些起点仍要单独检查。')
    print()
    print('让求解器每 1.25 毫秒走一步，每 10 毫秒更新一次控制。每条指令共 40 毫秒，仍只看动作末是否超过 50 牛。四个设置都是同一台机器、同一道、同一初始控制，每个设置先跑一遍，再按相反顺序各跑一遍。每次运行均核对 32 次求解、4 或 16 次碰撞更新和传入的预测时间。工件与底座摩擦保持 0.75。')
    print()
    print('预测时间决定用多长一段未来运动来寻找潜在接触，最大扩展距离仍为 0.01 米。以下表格均先列碰撞更新间隔，再列预测时间，单位为毫秒。力差取绝对值，单位为牛。')
    print()
    print('缩短预测时间的分量，取更新间隔不动时两行变化的均值。加密更新的分量，取预测时间不动时两列变化的均值。两分量逐条相加等于一起改的净变化。交互项用短预测下加密更新的效果减长预测下的效果，该项已经分摊进上述两列。')
    for group,count in zip(LABELS,[26,9,29],strict=True):
        z=a['groups'][group]
        print()
        print('## '+LABELS[group]+f'，{count} 条指令')
        print()
        print('同一设置两次独立启动。跨道分歧按指令计，八条道既有过线又有未过线才算一条。翻转按同一条道在两次启动间的不同判定计。')
        print()
        print('| 碰撞间隔 / 预测时间 | 首次过线 | 再跑过线 | 翻转 | 跨道分歧（两遍） | 力差中位数 | 力差第 90 百分位 |')
        print('|---|---:|---:|---:|---|---:|---:|')
        for k in CELLS:
            s=z['cells'][k]
            r=s['repeat']
            assert r['n']==count*8 and r['pairs']==1
            print(f"| {times(k)} | {int(r['first'])}/{r['n']} | {int(r['second'])}/{r['n']} | {int(r['flip'])} | {s['lanes'][0]}、{s['lanes'][1]} | {r['median']:.4f} | {r['p90']:.4f} |")
        print()
        print('跨设置时，两边各两遍，表内次数是四种配对各自计数后等权平均，所以可以有小数。力差分位数合并四种配对计算。最后一列用跨设置翻转数减去两端各自重跑翻转数的均值。')
        print()
        print('| 调整（毫秒） | 过线转未过 | 未过转过线 | 翻转 | 力差中位数 | 力差第 90 百分位 | 扣除重跑后的差 |')
        print('|---|---:|---:|---:|---:|---:|---:|')
        for k in ('ab','ac','bd','cd','ad','bc'):
            r=z['comparisons'][k]
            assert r['n']==count*8 and r['pairs']==4
            print(f"| {times(k[0])} → {times(k[1])} | {r['off']:g} | {r['on']:g} | {r['flip']:g} | {r['median']:.4f} | {r['p90']:.4f} | {r['excess']:+g} |")
        print()
        print('| 改动 | 每遍过线净变化 | 八道合计增加的指令 | 减少 | 不变 |')
        print('|---|---:|---:|---:|---:|')
        for key,title in [('shorten','缩短预测时间'),('faster','加密更新'),('net','两项一起改'),('interaction','交互项')]:
            u=z['commands'][key]
            assert u['n']==count==u['higher']+u['lower']+u['equal']
            print(f"| {title} | {z['change'][key]:+g} | {u['higher']} | {u['lower']} | {u['equal']} |")
        print()
        print('同进程内重放对照。各列均为同一进程内两次判定不同的局数，取两遍的平均。原位、对齐两列各自重复，平移列都与未移动的对齐输入比较。整体移约 7.63 微米，不改变初始相对坐标。')
        print()
        print('| 碰撞间隔 / 预测时间 | 原位 | 对齐 | X 负向 | X 正向 | Y 负向 | Y 正向 |')
        print('|---|---:|---:|---:|---:|---:|---:|')
        for k in CELLS:
            s=z['cells'][k]
            v=[s['native'],s['grid'],*s['shifts']]
            print('| '+times(k)+' | '+' | '.join(f"{r['flip']:g}" for r in v)+' |')
    print()
    print('## 结果适用范围')
    print()
    print('每个格子的启动相互独立，同一初态的多条指令或多道重放仍然相关。跨设置的翻转是过线变为未过或反向变化的次数之和，净变化要把反方向减掉。这里使用事后补录的指令和挑选的初态，仅检查第一步。')
    print()
    print('预测时间比更新间隔短可能漏检接触，比更新间隔长可能提前响应。两种交叉设置用于查原因。过线变少或重跑更一致都不能证明物理更准。未改训练、评分、官方安装，也未替换五库成绩。')


if __name__=='__main__':
    note(Path(sys.argv[1]))
