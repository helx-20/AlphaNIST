"""Read back the paired policy changes and display directions separately from magnitudes."""
from pathlib import Path
import json
import numpy as np
from clean_change_stats import read,summary,SOURCES,METHODS,METRICS

HOME=Path(__file__).resolve().parent
ARMS={'base':'原开局','both':'关键度开局'}
NAMES=['原排列','每遍重排','四批重抽','配额乱序','配额交错','配额择序','整卡交错','整卡前缀平衡']
LABELS=['平均学习率','平均位移长度','按学习率折算后总方差','折算后同池项','折算后换池项',
        '方向总方差','方向同池项','方向换池项','位移长度平方的均值','原位移换池项']


def table(head,rows):
    print('|'+ '|'.join(head)+'|')
    print('|'+ '|'.join(['---']*len(head))+'|')
    for row in rows:
        assert len(row)==len(head)
        print('|'+ '|'.join(map(str,row))+'|')
    print()


def verify():
    d=json.loads((HOME/'cleanChangeStats130.json').read_bytes())
    f=summary(read(HOME))
    for k in ('sources','gram','seed','methods','n','reps','columns'):
        assert f[k]==d[k]
    for arm in SOURCES:
        for start in (0,64):
            key=arm+str(start)
            rec=d['descriptive'][key]
            for k,v in rec.items():np.testing.assert_allclose(v,f['descriptive'][key][k],rtol=1e-9,atol=1.e-11)
            for k in ('raw','per_lr','angular'):
                a=np.asarray(rec[k])
                np.testing.assert_allclose(a[:,0],a[:,1]+a[:,2])
                np.testing.assert_allclose(a[:,0],a[:,3]-a[:,4])
        for k in METRICS:
            for name in ('ratio','se','interval'):
                np.testing.assert_allclose(d['results'][arm][k][name],f['results'][arm][k][name],atol=1.e-11)
    np.testing.assert_allclose(d['critical'],f['critical'])
    return d


def show():
    d=verify()
    print('# 梯度重抽后，更新是走得更远，还是方向更稳定\n')
    print('**同一批数据反复抽，更新方向更接近。换一批新轨迹后，方向却更分散。** 两项合起来，整体方向没有更稳定。与此同时，策略参数平均走得更远了。以下对照整卡前缀平衡和原排列，沿用同池实验中的 84,000 轮模型。\n')
    print('整卡前缀平衡按策略梯度大小决定每行在 20 个小批中出现几次，再把这些次数均匀铺开。每次出现都按抽取概率补权。两种抽法用同一份起始参数、优化器和数据，学习率调整规则完全相同。\n')
    print('## 从一次更新里分清两类波动\n')
    print('把一轮 20 次更新合成一根箭头。长度是策略参数从起点到终点移动的距离。把每根箭头都缩放到长度 1 后，只看方向。方向方差越小，箭头越一致。\n')
    print('每种开局有 24 个双卡数据池，每池用两份独立抽签走完整轮。下表取第 65 至 96 步的池。把同池两次结果之差的平方长度除以 2 再平均，得到同池抽签造成的方差。总方差扣除这部分，估计换池产生的方差。\n')
    rows=[]
    for a,lab in ARMS.items():
        rec=d['descriptive'][a+'64']
        for i in (0,7):
            t,w,b=rec['angular'][i][:3]
            rows.append([lab,NAMES[i],f"{rec['rates'][i]*1e6:.2f}",f"{rec['length'][i]:.4f}",
                         f"{w:.4f}",f"{b:.4f}",f"{t:.4f}"])
    table(['开局','抽法','平均学习率（百万分之）','平均长度','方向同池项','方向换池项','方向总方差'],rows)
    for a,lab in ARMS.items():
        rec=d['descriptive'][a+'64']
        t,w,b=np.subtract(rec['angular'][7],rec['angular'][0])[:3]
        print(f'{lab}的方向方差中，同池项变化 {w:+.4f}，换池项变化 {b:+.4f}，合计 {t:+.4f}。\n')
    print('## 学习率能解释多少\n')
    print('从每次重放的 20 个学习率取平均，用该次参数位移除以这个均值，粗略消掉步长的整体倍率。原开局的位移方差比从 1.268 变为 1.019，关键度开局从 1.271 变为 0.974。折算后的两个区间都包含 1。\n')
    print('这表明原始涨幅与更新走得更远相符。每一步的方向、截断和优化器状态都会随之前的步长变化，事后缩放无法重建固定学习率下的更新。所有计算都只读取原有记录，没有改训练设置。\n')
    print('下表是整卡前缀平衡相对原排列的比值。1 表示持平，小于 1 表示减少。看过原结果后才选择这组做诊断，区间只同时覆盖表中 20 项，未覆盖选择方法和训练种子的波动。\n')
    rows=[]
    for lab,k in zip(LABELS,METRICS,strict=True):
        def fmt(a):
            v=d['results'][a][k]
            lo,hi=v['interval']
            return f"{v['ratio']:.3f} [{lo:.3f}, {hi:.3f}]"
        rows.append([lab,fmt('base'),fmt('both')])
    table(['量','原开局比值和 95% 区间','关键度开局比值和 95% 区间'],rows)
    print('## 其他抽法的对照\n')
    print('除方向总方差列外，均为相对各自原排列的比值。八种抽法的原始参数更新和首小批梯度比较见前一节。\n')
    for a,lab in ARMS.items():
        print('### '+lab+'\n')
        rows=[]
        for i,name in enumerate(NAMES):
            def ratio(start,k):
                v=np.asarray(d['descriptive'][a+str(start)][k])
                if v.ndim==2:v=v[:,0]
                return f"{v[i]/v[0]:.3f}"
            rows.append([name,ratio(64,'rates'),ratio(64,'length'),ratio(64,'raw'),ratio(64,'per_lr'),
                         f"{d['descriptive'][a+'64']['angular'][i][0]:.4f}",ratio(0,'per_lr')])
        table(['抽法','学习率','长度','位移方差','折算后方差','方向总方差','开局段折算后方差'],rows)
    print('## 如何复核\n')
    print('开局段取第 1 至 32 步，和主段来自相同采样过程。只把 24 个池当作独立单位。对任一向量 Z，总方差估计等于所有 ‖Z‖² 的平均，减去所有不同池之间的配对内积均值。每一对不同池的四个内积等权。对单位向量，这也就是 1 减去异池平均余弦。\n')
    print('原始文件共 96 份，每次提取 1,749,136 维策略位移，合计 1,536 根向量。先核原文件摘要，再用双精度逐块计算内积，复核所有同池差值和异池均值内积。按池逐个剔除估标准误，做 10,000 次同池共享符号的联合重抽，临界倍数为 '+f"{d['critical']:.5f}"+'。\n')
    print('复算文件为 cleanChangeGram130.json、cleanChangeStats130.json 和上一节的两份正式汇总。脚本 clean_change_stats.py、test_clean_change.py 和 clean_change_note.py 可直接用这些文件复核。方向方差不衡量方向是否正确，最终效果仍以五库成功率判断。')


if __name__=='__main__':
    show()
