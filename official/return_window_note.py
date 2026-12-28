"""Summarize observed pairs by time of repeat failure, without inferring another lead."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
from return_predict_note import NAMES,CATS,pct


def collapse(rows,index):
    a=np.asarray([[k['pairs'][i]['pairs'] for i in index] for k in rows],dtype=np.int64).sum((0,1))
    assert a.shape==(7,7)
    flips=a[0,1:]+a[1:,0]
    n=int(a.sum())
    assert n==a[0,0]+flips.sum()+a[1:,1:].sum()
    return n,flips


def count(a):
    return ' | '.join(f'{x:,}' for x in a)


def report(root):
    p=root/'window97back4000.json'
    d=json.loads(p.read_bytes())
    assert hashlib.sha256((root/d['before']).read_bytes()).hexdigest()==d['sha']
    assert d['steps']==128000 and d['last_eligible']==127650 and d['lead']==8
    assert d['classes']==['SS','SF','FF'] and d['labels']==[
        'success','unsafe12','unsafe34','unsafe56','unsafe78','unsafe_later','timeout']
    print('# 从安全失败前八步重开，一成一败发生在什么时候\n')
    print('沿用[前两次重开](RETURN_PREDICT_CN.md)的标签。对同一存档，按开局顺序取最早两次重开，'
          '再取它们都结束之后才启动的前两次重开。恰好同一时刻启动的不计入后一对。'
          '只有后两次都能观察到的存档进入配对表。计时从重开后第一次动作开始。')
    print('\n## 后一对里恰好一成一败，失败那一路走了多久\n')
    print('下面按两张卡相加。前五个时段只数安全失败，纯超时单列，即使超时恰好发生在第 8 步。'
          '前四步和前八步的分母均为这一行的全部一成一败。\n')
    print('| 数据 | 前两次 | 合格后对 | 一成一败 | 1–2 步 | 3–4 步 | 5–6 步 | 7–8 步 | 9 步以后 | 纯超时 | 前四步占比 | 前八步占比 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k,name in NAMES.items():
        r=d['arms'][k]['ranks']
        for label,sub in zip((*CATS,'合计'),[[0],[1],[2],range(3)],strict=True):
            n,a=collapse(r,sub)
            z=a.sum()
            print(f'| {name} | {label} | {n:,} | {z:,} | {count(a)} | {pct(a[:2].sum(),z)} | {pct(a[:4].sum(),z)} |')
    print('\n## 相对所有合格的后一对\n')
    print('分母包含后两次都成功、都失败及一成一败。各项分子仍限一成一败。\n')
    print('| 数据 | 前两次 | 1–4 步 | 5–8 步 | 9 步以后 | 纯超时 | 总计 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for k,name in NAMES.items():
        for j,label in enumerate(CATS):
            n,a=collapse(d['arms'][k]['ranks'],[j])
            y=[a[:2].sum(),a[2:4].sum(),a[4],a[5],a.sum()]
            print(f'| {name} | {label} | '+ ' | '.join(pct(v,n) for v in y)+' |')
    print('\n## 确定标签后的第一次抽签\n')
    print('只要求标签确定后又遇到一次存档仍有效的抽签，不要求后来再重开两次。先取这次机会，'
          '再按当时实际抽到的开局方式分别看失败。两种方式都以同槽的当前策略重新采动作。\n')
    print('| 数据 | 前两次 | 从头开局 | 其中失败 | 从存档开局 | 其中失败 | 失败率差（百分点） |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for k,name in NAMES.items():
        for j,label in enumerate(CATS):
            a=np.sum([r['pairs'][j]['offer'] for r in d['arms'][k]['ranks']],0)
            u,v=a.sum(1)
            b,c=a[:,1:].sum(1)
            print(f'| {name} | {label} | {u:,} | {b:,}（{pct(b,u)}） | {v:,} | {c:,}（{pct(c,v)}） | {100*(c/v-b/u):+.2f} |')
    print('\n## 参与统计的全部重开局\n')
    print('不限复用次数。只计离段末至少 350 步时启动的重开局，含最初的两局。\n')
    print('| 数据 | 重开局 | 成功 | 1–4 步安全失败 | 5–8 步安全失败 | 9 步以后安全失败 | 纯超时 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,name in NAMES.items():
        x=np.sum([r['retry_rows'] for r in d['arms'][k]['ranks']],0)
        print(f'| {name} | {count([x.sum(),x[0],x[1:3].sum(),x[3:5].sum(),x[5],x[6]])} |')
    print('\n安全失败出现的时刻无法定位决定成败的具体动作。两条路径可能很早就走向不同结果，也可能在第 8 步后才失败。'
          '这些记录都来自提前八步的训练，不能据此估计把起点移到其他时刻后的成功率。'
          '同一初态会多次建档，策略也在更新，表中仅报告计数。\n')
    print('[分卡、任务和局龄的逐格记录](window97back4000.json) · [计算程序](return_window.py) · [边界测试](test_return_window.py)')


if __name__=='__main__':
    report(Path(sys.argv[1]))
