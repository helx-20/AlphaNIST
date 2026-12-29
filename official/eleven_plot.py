"""A common horizontal scale per panel. A low failure count or a small shortfall is preferable."""
import sys

import matplotlib
matplotlib.use('Agg')
import numpy as np
from matplotlib import pyplot as plt, font_manager as fm, ticker
from eleven_note import verified,ranked,LABEL,METHODS,N

BASE='/usr/share/fonts/opentype/noto/NotoSansCJK-'
FONT=fm.FontProperties(fname=BASE+'Regular.ttc')
BOLD=fm.FontProperties(fname=BASE+'Bold.ttc')
INK='#142f42'
SUB='#476076'
ACCENT='#007567'
GRID='#dae3e8'
SLATE='#577896'


def plot(file,d,c,demo=False):
    order = ranked(d)
    y = np.arange(len(order))
    x = np.array([N-c[0,:,:,METHODS.index(m)].sum(0).mean() for m in order])
    gaps = np.array([d['gaps'][m]['joint'] for m in order])*N/100
    points = x-x.min()
    np.testing.assert_allclose(points,np.array([d['gaps'][m]['distance'] for m in order])*N/100,atol=1.e-8)
    fig = plt.figure(figsize=(14.0,7.55),facecolor='white')
    fig.text(.033,.927,'十一组训练数据  /  第 85–92 千轮',fontproperties=BOLD,fontsize=22,color=INK)
    fig.text(.033,.871,'各模型原推理噪声  ·  每个时点 102,400 局  ·  每千轮评一次，八点等权',fontproperties=FONT,fontsize=13,color=SUB)
    if demo:
        fig.text(.95,.93,'合成测试',ha='right',fontproperties=BOLD,color=SUB)
    a = fig.add_axes([.261,.17,.28,.59])
    b = fig.add_axes([.644,.17,.314,.59])
    for ax,title in ((a,'每点评测的平均失败数'),(b,'距最佳均值可能还差多少局')):
        ax.set_ylim(len(order)-.35,-.65)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(5,integer=True))
        ax.grid(axis='x',color=GRID,lw=.8)
        ax.tick_params(axis='x',length=0,pad=7,labelsize=11,labelcolor=SUB)
        ax.set_title(title,loc='left',fontproperties=BOLD,color=INK,pad=14,fontsize=14)
    width = max(10,np.ptp(x))
    a.set_xlim(max(0,x.min()-.12*width),x.max()+.33*width)
    b.set_xlim(-.02*max(10,gaps.max()),max(10,gaps.max())*1.18)
    b.axvline(0,color=SUB,lw=.9)
    for j,m in enumerate(order):
        col = SLATE if d['gaps'][m]['excluded_by'] else ACCENT
        for ax in (a,b):
            if j%2==0:
                ax.axhspan(j-.48,j+.48,color='#f3f7f9',lw=0,zorder=-1)
        a.text(-.81,j,m,transform=a.get_yaxis_transform(),va='center',weight='bold',fontsize=12,color=col)
        a.text(-.71,j,LABEL[m],transform=a.get_yaxis_transform(),va='center',fontproperties=FONT,fontsize=12,color=INK)
        a.scatter([x[j]],[j],s=51,color=col,zorder=3)
        a.annotate(f'{x[j]:,.1f}',(x[j],j),xytext=(9,0),textcoords='offset points',va='center',color=INK,fontsize=11)
        b.plot(gaps[j],[j,j],lw=2.9,color=col,solid_capstyle='round')
        b.scatter([points[j]],[j],s=58,color=col,edgecolor='white',linewidth=.9,zorder=3)
        b.annotate(f'{gaps[j,1]:.1f}',(gaps[j,1],j),xytext=(8,0),textcoords='offset points',va='center',fontsize=11,color=INK)
    fig.text(.033,.071,'绿色表示仍可能排第一。右图圆点是样本均值差，横线为 95% 同时区间，标注为上端。',fontproperties=FONT,fontsize=12,color=INK)
    fig.text(.033,.031,'差值以成功局数计，越小越好。区间仅含评测初态抽样误差，未计入训练随机性。',fontproperties=FONT,fontsize=11,color=SUB)
    fig.savefig(file,dpi=155)
    plt.close(fig)


if __name__=='__main__':
    plot(sys.argv[1],*verified())
