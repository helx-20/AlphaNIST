"""Render paired 1x vs 2x data-pool contrasts only after reproducing the committed summary."""
from pathlib import Path
import json
import numpy as np
from clean_double_stats import summarize,CONTRASTS,FIELDS,METHODS,valid

ROOT=Path(__file__).resolve().parent
NAMES=['单池原排列','单池整卡','双池近均匀','双池整卡','双池前缀平衡']


def read():
    pil=json.loads((ROOT/'cleanDoublePilot130.json').read_bytes())
    path=ROOT/'cleanDoubleFormal130.json'
    main=json.loads(path.read_bytes())
    assert pil['n']==1 and pil['part']=='pilot' and pil['launch']!=main['launch']
    assert len(pil['files'])==5 and not set(pil['files'].values())&set(main['files'].values())
    for k in ['methods','initial','actor','solver','law','screen']:assert pil[k]==main[k]
    d=json.loads((ROOT/'cleanDoubleStats130.json').read_bytes())
    check=summarize(path)
    check["methods"]=list(check["methods"])
    assert d.keys()==check.keys()
    for k in d:
        if k in ('source','seed','draws','methods','counts','n','rows','steps','estimated'):
            assert d[k]==check[k]
        elif k!='results':
            np.testing.assert_allclose(d[k],check[k],rtol=1.e-10,atol=1.e-12)
    for label,row in d['results'].items():
        for k in FIELDS:
            v=check['results'][label][k]
            if v is None:assert row[k] is None
            else:
                for f in v:np.testing.assert_allclose(v[f],row[k][f],rtol=1.e-10,atol=1.e-12)
        for t in ('passed','steadier'):assert row[t]==check['results'][label][t]
    assert len(d['results'])==7 and len(FIELDS)==7
    return d


def table(head,rows):
    print('|'+ '|'.join(head)+'|')
    print('|'+ '|'.join(['---']*len(head))+'|')
    for row in rows:
        assert len(row)==len(head)
        print('|'+ '|'.join(map(str,row))+'|')
    print()


def val(s):
    if s is None:return '不可估计'
    a,b=s['interval']
    return f"{s['ratio']:.3f} [{a:.3f}, {b:.3f}]"


def pct(s):
    if s is None:return '不可估计'
    return f"{s['ratio']-1:+.2%}"


def show():
    d=read()
    row=d['results']['double_vs_same']
    print('# 每轮多采一倍轨迹，更新方向有多大变化\n')
    print('主比较为双池整卡对单池原排列。首小批策略梯度总方差变化 '+pct(row['first'])+'，整轮参数位移总方差变化 '+pct(row['total'])+'，方向总方差变化 '+pct(row['unit'])+'。')
    print(('整轮的两项判据都通过。' if row['passed'] else '按预定判据，整轮收益仍不明确。')+('方向也更稳定。' if row['steadier'] else '尚未确认方向更稳定。')+'五库测试另报。\n')
    eq=d['results']['equal_vs_same']
    more=d['results']['double_vs_equal']
    assert eq['passed'] and eq['steadier'] and more['total']['interval'][0]>1
    print('固定同一份起点模型，双池近均匀相对单池原排列的整轮位移方差变化 '+pct(eq['total'])+'，方向方差变化 '+pct(eq['unit'])+'。在同样两份池里改为按梯度分配次数，整轮位移方差比近均匀高 '+pct(more['total']).lstrip('+')+'。两种抽法都按次数补权。首个小批梯度的期望相同，后续参数和自适应学习率可以走出不同轨迹。这个结果值得用近均匀抽样实训检验，不能用方差降幅推算测试成功率。\n')
    print('## 哪一步在起作用\n')
    print('同一池里按梯度重抽，能改变每个小批中哪些行出现得更频繁。要减少换池时的波动，还可以让一次更新看到更多独立轨迹。本次固定 84,000 轮模型和训练设置，单池使用 262,144 行，双池使用 524,288 行。每次仍更新 20 个小批，每批 65,536 行。双池要多走一倍仿真步。\n')
    print('每对数据由两份独立采集的轨迹组成。两份均先按原算法各自计算优势，再从中各取第 65 至 96 步。单池用第一份，双池用两份。单池整卡和双池整卡都按策略梯度大小给每行分配出现次数，按概率补权。双池近均匀给每行随机分配 2 或 3 次。前缀平衡沿用整卡次数，把同次数的行每 20 行分一组，尽量均匀分到每个时段，尾组保留交错顺序。\n')
    rows=[]
    for j,name in enumerate(NAMES):
        v=d['total']
        w=d['order']
        b=d['between']
        rows.append([name,f"{v[0][j]:.4f}",f"{w[1][j]:.5f}",f"{b[1][j]:.5f}",f"{v[1][j]:.5f}",
                     f"{v[2][j]:.4f}",f"{d['rates'][j]*1.e6:.2f}",f"{d['length'][1][j]:.4f}"])
    table(['方法','首批梯度方差','位移同池项','位移换池项','位移总方差','方向方差','学习率乘一百万','位移长度'],rows)
    print('## 配对比较\n')
    print('每格为前者除以后者的比值和 95% 同时区间，小于 1 表示减少。均方误差把两组平均位移之差的平方加到方差上，以参照方差为分母。整轮判据要求位移总方差和均方误差的区间上端同时小于 1。\n')
    for first in (True,False):
        p=FIELDS[:4] if first else FIELDS[4:]
        title=['首批总方差','位移同池项','位移总方差','位移均方误差'] if first else ['方向总方差','方向换池项','方向同池项']
        rows=[]
        for i,j in CONTRASTS:
            a=d['results'][METHODS[i]+'_vs_'+METHODS[j]]
            rows.append([NAMES[i]+' / '+NAMES[j]]+[val(a[k]) for k in p])
        if not first:print('方向按每次位移除以自身长度计算，单独要求方向总方差区间上端小于 1。方向一致性本身无法说明模型学得好坏。\n')
        table(['比较']+title,rows)
    print('## 计算边界\n')
    print('24 对、37,748,736 个仿真步。每种方法在每对上从同一检查点、优化器和学习率重放两次独立的随机顺序。同池项为这两次结果之差的平方长度的一半，再对各池取平均。换池项是总方差减去同池项，均值内积只用异池对估计。\n')
    print(f"按池对逐一剔除估标准误，10,000 次正负号联合重抽。预定 49 项中有 {d['estimated']} 项可估，临界倍数 {d['critical']:.5f}。区间只覆盖这批训练轨迹和抽签，未覆盖其他模型和训练种子。\n")
    print('两张卡分两次采，双池各取一半小批再合并反传。和四卡实训相比，优势各自标准化和每卡分配原则一致，浮点求和顺序和训练轨迹可能不同。采样仍使用完整原开局。每行至少一次，并用实际次数的倒数修正。每个指定小批的固定梯度期望等于该组数据池的原均值。'+'\n')
    print('复算用 clean_double_pack.py 汇总逐卡日志和各次梯度、位移张量。用 clean_double_stats.py 从 cleanDoubleFormal130.json 重建区间，test_clean_double_stats.py 逐向量核算 49 项与 24 次留一值。')


if __name__=='__main__':
    show()
