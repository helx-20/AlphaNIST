"""Keep original outcomes separate from isolated clock comparisons."""
from pathlib import Path
import hashlib,json,sys

LABELS={'varied':'原首步超力，同初态有成功','always':'反复超力的初态','same_slot_success':'同初态的原成功'}
CELLS='abcdef'
CLOCKS=['10 / 1.25','10 / 0.625','10 / 0.3125','2.5 / 1.25','2.5 / 0.625','2.5 / 0.3125']


def times(i):
    return CLOCKS[CELLS.index(i)]


def note(root):
    a=json.loads((root/'dtSummary120.json').read_bytes())
    source=root/'dt120formal.json'
    assert a['source']==hashlib.sha256(source.read_bytes()).hexdigest()
    b=json.loads(source.read_bytes())
    assert len(b['logs'])==12 and len(set(v['proof']['input'] for v in b['logs'].values()))==1
    assert all(v['proof']['commands']==64 and v['proof']['active']==5120 for v in b['logs'].values())
    print('# 同一条装配指令对碰撞和求解时间步的敏感性')
    print()
    d=a['groups']['varied']
    print('固定 20 个初态、64 条首指令，做了 12 次独立启动。每次按原位、坐标对齐、平移和重复等 10 种条件在八条仿真道执行，核对 5,120 次首步。主表的 26 条指令来自原来首步超力、同一初态也成功过的记录。固定相对位置后，每个设置每遍共 208 次。')
    print()
    item=[d['cells'][k]['repeat'] for k in CELLS]
    def vector(seq,key):
        return '、'.join(str(int(z[key])) for z in seq)
    print(f"碰撞每 10 毫秒更新时，把求解步长从 1.25 毫秒依次减半至 0.3125 毫秒，同样的设置重跑，首步超力判定分别翻转 **{vector(item[:3],'flip')} 次**。碰撞改为每 2.5 毫秒更新时，分别为 **{vector(item[3:],'flip')} 次**。")
    print()
    print('每条指令仍执行 40 毫秒，控制器更新四次，只看动作末的力是否超过 50 牛。所有设置均从原求解器出发，保留工件与底座摩擦 0.75。两次分别正序、逆序跑完六格。下表的时间单位是毫秒，力差是绝对值，单位是牛。')
    for group,count in zip(LABELS,[26,9,29],strict=True):
        z=a['groups'][group]
        print()
        print('## '+LABELS[group]+f'，{count} 条指令')
        print()
        print('同一设置两次独立启动。跨道分歧按指令计，八条道既有过线又有未过线才算一条。翻转按同一条道在两次启动间的不同判定计。')
        print()
        print('| 碰撞间隔 / 求解步长 | 首次过线 | 再跑过线 | 翻转 | 跨道分歧（两遍） | 力差中位数 | 力差第 90 百分位 |')
        print('|---|---:|---:|---:|---|---:|---:|')
        for k in CELLS:
            s=z['cells'][k]
            r=s['repeat']
            assert r['n']==count*8 and r['pairs']==1
            print(f"| {times(k)} | {int(r['first'])}/{r['n']} | {int(r['second'])}/{r['n']} | {int(r['flip'])} | {s['lanes'][0]}、{s['lanes'][1]} | {r['median']:.4f} | {r['p90']:.4f} |")
        print()
        print('跨设置时，两边各两遍，表内人数是四种配对各自计数后等权平均，所以可以有小数。力差分位数合并四种配对计算。最后一列用跨设置翻转数减去两端各自重跑翻转数的均值。')
        print()
        print('| 调整（毫秒） | 过线转未过 | 未过转过线 | 翻转 | 力差中位数 | 力差第 90 百分位 | 扣除重跑后的差 |')
        print('|---|---:|---:|---:|---:|---:|---:|')
        for k in ('ab','bc','de','ef','ad','be','cf'):
            r=z['comparisons'][k]
            assert r['n']==count*8 and r['pairs']==4
            print(f"| {times(k[0])} → {times(k[1])} | {r['off']:g} | {r['on']:g} | {r['flip']:g} | {r['median']:.4f} | {r['p90']:.4f} | {r['excess']:+g} |")
        print()
        print('同进程内重放对照。各列均为同一进程内两次判定不同的局数，取两遍的平均。原位、对齐两列各自重复，平移列都与未移动的对齐输入比较。整体移约 7.63 微米，不改变初始相对坐标。')
        print()
        print('| 碰撞间隔 / 求解步长 | 原位 | 对齐 | X 负向 | X 正向 | Y 负向 | Y 正向 |')
        print('|---|---:|---:|---:|---:|---:|---:|')
        for k in CELLS:
            s=z['cells'][k]
            v=[s['native'],s['grid'],*s['shifts']]
            print('| '+times(k)+' | '+' | '.join(f"{r['flip']:g}" for r in v)+' |')
    print()
    print('## 结果适用范围')
    print()
    print('每次正式启动都从计算图读取碰撞与求解计数，每条指令实际碰撞更新 4 或 16 次，求解 32、64 或 128 次。先前一次短测把按位置传入的时间步当成缺失参数，在首个计数检查处停止，修正计数脚本后重新短测，不计入正式样本。')
    print()
    print('高频更新还缩短了预测接触的时间范围，求解步长也可能改变接触的有效刚度。重跑翻转少只说明重复性好一些。原始指令系事后补录，这批初态又是按原失败特征挑出的。不能由此推断哪个设置更接近实物，或用这些比例替换原五库成绩。')


if __name__=='__main__':
    note(Path(sys.argv[1]))
