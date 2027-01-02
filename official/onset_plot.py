"""Validation curves for three methods. Shared vertical scale within each row."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator
from onset_note import read,METHOD,MODES,METHODS,STEPS,N

INK='#183449'
SLATE='#486074'
COLORS=('#007769','#2862AF','#BC5519')
GLYPHS=('o','s','^')


def font(size,bold=False):
    return FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if bold else 'Regular')+'.ttc',size=size)


def plot(q,out):
    fig=plt.figure(figsize=(12.8,8.1),facecolor='white')
    def label(x,y,s,fs=11,c=SLATE,b=False):
        fig.text(x,y,s,va='center',fontproperties=font(fs,b),color=c)
    s=q['stats']
    old=s['base']['counts'][0]
    label(.052,.943,'续训最初 1,000 轮，相对起点多成功了多少局？',18.2,INK,True)
    label(.052,.882,f'两个验证库共 {N:,} 局，起点成功 {old:,} 局。每个点间隔 200 轮，训练与测试均用 0.4 倍噪声。',11.3)
    xs=np.array((0,*STEPS))
    for x,color,marker,title in zip((.063,.32,.608),COLORS,GLYPHS,('关熵  0','小熵  0.0024','原熵  0.006'),strict=True):
        fig.add_artist(Line2D([x,x+.026],[.824]*2,color=color,linewidth=2,transform=fig.transFigure))
        fig.add_artist(Line2D([x+.013],[.824],marker=marker,color=color,markersize=5.5,transform=fig.transFigure))
        label(x+.037,.824,title,11.2,color,True)
    for i,(c,caption) in enumerate(zip(MODES,('全程用新模型','固定阈值接管'),strict=True)):
        ys=np.array([[[0]+[s[v+str(113000+t)+'_'+c]['counts'][0]-old for t in STEPS] for v in arms] for arms in METHODS.values()])
        title=.748-i*.356
        label(.052,title,caption,12.6,INK,True)
        low=min(-1,ys.min())
        high=max(1,ys.max())
        pad=.10*(high-low)
        for j,data in enumerate(ys):
            x=.097+.302*j
            ax=fig.add_axes([x,title-.267,.255,.211])
            label(x+.021,title-.027,('按二范数重采样','再加初态重采样','再加中途分裂')[j],10.75,SLATE,True)
            ax.set(xlim=(-42,1042),ylim=(low-pad,high+pad),xticks=xs)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4,integer=True))
            ax.tick_params(length=0,pad=5,labelsize=9.35,colors=SLATE)
            ax.set_axisbelow(True)
            ax.grid(axis='y',color='#DFE8EE',lw=.8)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.axhline(0,color='#96A8B6',lw=1.05)
            for y,color,marker in zip(data,COLORS,GLYPHS,strict=True):
                ax.plot(xs,y,color=color,marker=marker,ms=5,lw=1.95,mec='white',mew=.65)
    label(.052,.054,'横轴为续训轮数。纵轴为净成功局数，每行共用一个刻度，上下两行的刻度不同。区间见表。',10.3)
    fig.savefig(out,dpi=147)
    plt.close(fig)


if __name__=='__main__':
    plot(read(Path(sys.argv[1])),sys.argv[2])
