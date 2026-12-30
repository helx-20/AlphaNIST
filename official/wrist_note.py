"""Compare full frozen policy versus stationary controls without merging their different denominators."""
from pathlib import Path
import sys,json


def report(folder):
    src=json.loads((folder/'wrist120formal.json').read_bytes())
    static=json.loads((folder/'nudgeEffect120.json').read_bytes())
    assert src['proof']['phase']=='formal' and src['proof']['trials']==8000
    x=src['comparisons']
    acts=[(0,'原位'),(21,'上移 3 毫米'),(26,'上移 4 毫米'),(3,'横移 0.25 毫米'),(31,'放回原位')]
    assert [k for k,_ in acts]==src['levels']
    def q(a,k,r='first',how='total'):
        return x[a][str(k)][r][how]
    def ok(a,k):
        return q(a,k)['counts'][0]
    def mark(a,k):
        return '†' if x[a][str(k)]['first']['missed'] else ''
    def net(a,k,base='first',how='total'):
        m=q(a,k,base,how)
        return m['gained']-m['lost']
    def pair(a,k,how):
        a1=q(a,k,'first',how)
        a2=q(a,k,'again',how)
        assert a1['counts']==a2['counts']
        return f"{a1['gained']}/{a1['lost']}，{a2['gained']}/{a2['lost']}"
    print(f"""# 把手腕放高几毫米，让模型自己完成装配

两处反复首步超力的大齿轮，原来的手腕位置分别成功 {ok('R02',0)}/32、{ok('R06',0)}/32。沿竖直方向抬高 4 毫米后分别成功 {ok('R02',26)}/32、{ok('R06',26)}/32。放回原位又变成 {ok('R02',31)}/32、{ok('R06',31)}/32。重试时只换复位姿态，第一步起就由十万轮冻结模型按六成噪声出动作。工件和底座初始位置不变。

## 大齿轮逐项结果

R02、R06 对应原评测的 9 次首步超力，R08 对应 4 次越界。每种位置每处 32 次，由四批各八道组成。横移沿场景 Y 轴负方向移动手腕。带 † 的位置没有通过原静态检查，只看敏感性。

| 初态 | 手腕位置 | 成功 | 首步超力 | 后续超力 | 越界 | 超速 | 纯超时 |
|---|---|---:|---:|---:|---:|---:|---:|""")
    for a in ('R02','R06','R08'):
        for k,t in acts:
            s,f,o,v,b,l=q(a,k)['counts']
            assert s+f+o+v+b+l==32
            print(f'| {a} | {t}{mark(a,k)} | {s} | {f} | {l} | {o} | {v} | {b} |')
    print(f"""
R08 的小幅横移使成功数从 {ok('R08',0)} 变为 {ok('R08',3)}，上移 4 毫米则为 {ok('R08',26)}。放回时成功数为 {ok('R08',31)}。短时不越界和后来装配成功分开核算。

## 和原来的零臂指令、正常对照比较

零臂指令是七个臂关节给零增量，夹爪分别开合，各 8 道，只看前 24 步。真实策略会根据当前观测给出新的动作，跟到结束，最长 375 步。两种试验的时限和动作来源都不同。

| 初态 | 原位零臂 | 上移 4 毫米零臂 | 原位策略 | 上移 4 毫米策略 | 放回策略 |
|---|---:|---:|---:|---:|---:|""")
    for a in ('R02','R06','R08','T05'):
        t=static['cases'][a]['data']
        print(f"| {a} | {t[0]['won']}/16 | {t[26]['won']}/16{mark(a,26)} | {ok(a,0)}/32 | {ok(a,26)}/32{mark(a,26)} | {ok(a,31)}/32 |")
    print("""
另有 22 个训练疑例，包括 10 个以前移开机械臂后短时装好的大齿轮。25 个匹配对照来自相同任务、相同复位标签，按初始抓取偏差和夹爪开度匹配。下表先按全部 50 个初态算，再单列原位与上移位置都通过静态检查的部分。挽回和丢失按同道同噪声配对，前一对相对原位，后一对相对放回。

| 组别 | 比较的试次 | 上移 4 毫米成功 | 挽回/丢失，挽回/丢失 | 对原位净增 | 对放回净增 |
|---|---:|---:|---|---:|---:|""")
    for key,label in [('gears','两处反复超力'),('R08','越界大齿轮'),('moved','训练齿轮十处'),('other','其余训练疑例'),('controls','匹配对照')]:
        for how in ['total','eligible']:
            m=q(key,26,'first',how)
            if how=='eligible' and m['total']==q(key,26)['total']:
                continue
            t=label+('（通过）' if how=='eligible' else '')
            print(f"| {t} | {m['total']} | {m['counts'][0]} | {pair(key,26,how)} | {net(key,26,'first',how):+d} | {net(key,26,'again',how):+d} |")
    print("""
## 逐个起点核对

每个数字是 32 次里的最终成功次数。C 开头为对应起点的匹配对照，位置相对各自原位改变。† 只标记静态检查未同时通过，不表示这次尝试必然会失败。

| 起点 | 原位 | 上移 3 毫米 | 上移 4 毫米 | 横移 0.25 毫米 | 放回 | 对照原位 | 对照上移 4 毫米 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    for a in src['names']:
        if a.startswith('C'):
            continue
        cc='C'+a
        print('| '+a+' | '+' | '.join(f'{ok(a,k)}{mark(a,k)}' for k,t in acts)+f' | {ok(cc,0)} | {ok(cc,26)}{mark(cc,26)} |')
    print("""
同一批不同姿态共用逐步高斯噪声，不固定动作。读到的状态、反馈动作和接触过程都可以随初始姿态变化。这里能验证的是结果对复位敏感，不能单独归因于仿真精度或模型。案例是因为出现异常而挑出的，不能把改变起点的结果替换原成绩，也不据此统一改动复位。验证实际抓取是否合理还需要对照实物或独立的几何、接触测量。

正式共 8,000 次，流程短测不合并。复算使用 wrist120formal.json、nudgeEffect120.json、wrist_trial.py、wrist_verify.py 和 wrist_note.py。""")


if __name__=='__main__':
    report(Path(sys.argv[1]))
