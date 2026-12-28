"""Publish the registered ages; gaps are left visible. Never interpolate the missing checkpoints."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm, ticker
from hundred_note import verify_report,CODES,PERIOD,NAME,N

INK='#132d40'
QUIET='#496273'
GRID='#dce4e8'
PALETTE={'P':'#4e6882','M':'#b35a15','MR':'#00776e'}
SHAPE={'P':'o','M':'s','MR':'D'}
BASE='/usr/share/fonts/opentype/noto/NotoSansCJK-'
NORMAL=fm.FontProperties(fname=BASE+'Regular.ttc')
BOLD=fm.FontProperties(fname=BASE+'Bold.ttc')


def chart(file,d,t,av,*,testing=False):
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
                        'axes.spines.bottom':False,'axes.spines.left':False,
                        'xtick.color':QUIET,'ytick.color':QUIET,'text.color':INK,
                        'font.family':'DejaVu Sans','axes.unicode_minus':True})
    fig=plt.figure(figsize=(14,7.8),facecolor='#ffffff')
    def label(x,y,s,sz=11,c=INK,b=False,side='left'):
        fig.text(x,y,s,color=c,fontproperties=BOLD if b else NORMAL,fontsize=sz,ha=side,va='center')
    label(.033,.941,'三种训练数据的长训表现',22,b=True)
    label(.034,.881,'从 84 千轮的同一模型出发  ·  每点五库 102,400 局  ·  原噪声推理',12,QUIET)
    for m,x in zip(CODES,[.67,.767,.868],strict=True):
        fig.add_artist(plt.Line2D([x,x+.016,x+.032],[.912]*3,transform=fig.transFigure,
                                 c=PALETTE[m],lw=2.1,marker=SHAPE[m],markevery=[1],ms=6.2))
        label(x+.041,.912,NAME[m],11,b=True)
    fig.add_artist(plt.Line2D([.034,.966],[.833]*2,transform=fig.transFigure,c=GRID,lw=1))
    label(.034,.783,'各轮次的成功率',14,b=True)
    label(.616,.783,'重开组的平均成功率差',14,b=True)
    label(.034,.731,'93–95 千轮未评测，折线在此留空',10.5,QUIET)
    label(.616,.731,'同表对照和原库对照  ·  单位为百分点',10.5,QUIET)
    ax=fig.add_axes([.095,.226,.462,.449])
    ax.grid(axis='y',color=GRID,lw=.85,zorder=-2)
    ax.set_axisbelow(True)
    ax.set_xlim(83.5,100.5)
    ax.set_xticks([84,86,88,90,92,96,98,100])
    ax.tick_params(length=0,pad=7,labelsize=10)
    ax.set_xlabel('训练轮次（千轮）',fontproperties=NORMAL,fontsize=11,labelpad=10,color=QUIET)
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1,decimals=2))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6))
    base=t['start',84][0].sum()/N
    ax.axvspan(92.5,95.5,color='#f1f5f6',zorder=-5)
    ax.axhline(base,ls=(0,(3,4)),c='#97aab4',lw=1.2)
    for m in CODES:
        for xs in (range(84,93),range(96,101)):
            vals=[base if a==84 else t[m,a][0].sum()/N for a in xs]
            ax.plot(xs,vals,color=PALETTE[m],marker=SHAPE[m],ms=5.8,markeredgewidth=1.1,
                    markeredgecolor='white',lw=2.15)
    ax.plot(84,base,color=INK,marker='o',ms=6.1,mec='white')
    ax.margins(y=.135)
    bx=fig.add_axes([.714,.226,.246,.449])
    bx.set_ylim(-.8,5.85)
    bx.axvline(0,color='#698091',lw=1.0)
    bx.grid(axis='x',color=GRID,lw=.7)
    bx.set_axisbelow(True)
    bx.set_yticks([])
    bx.tick_params(length=0,pad=7,labelsize=10)
    bx.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v,i:'0' if abs(v)<1.e-11 else f'{v:+.2f}'))
    bx.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    bx.set_xlabel('左侧低于对照，右侧高于对照',fontproperties=NORMAL,fontsize=10.5,labelpad=11,color=QUIET)
    for j,(w,period) in enumerate(PERIOD.items()):
        at=4.6-2.12*j
        if j==1:
            bx.axhspan(at-1.04,at+1.04,zorder=-5,color='#f3f7f8')
        for m,delta in [('M',.39),('P',-.39)]:
            e=d['items']['MR_'+m+'_'+w]
            h=None if e['joint'] is None else e['pp']-e['joint'][0]
            y=at+delta
            bx.errorbar(e['pp'],y,xerr=h,fmt=SHAPE[m],capsize=4,lw=2.35,
                        color=PALETTE[m],ms=6.8,mec='white',mew=1.3)
            bx.text(-.055,y,'比'+NAME[m],fontproperties=NORMAL,color=PALETTE[m],fontsize=10.8,
                    ha='right',va='center',transform=bx.get_yaxis_transform())
        bx.text(-.233,at,period,ha='right',va='center',fontsize=10.4,
                color=INK,transform=bx.get_yaxis_transform())
    bx.margins(x=.12)
    fig.add_artist(plt.Line2D([.034,.966],[.115]*2,transform=fig.transFigure,c=GRID,lw=1))
    label(.034,.064,'左图虚线为共同起点。右图横线为 18 项同时 95% 区间，按初态槽配对重抽，仅含评测抽样误差。',10.8,QUIET)
    if testing:
        label(.5,.48,'排版测试数据',26,'#844a64',True,'center')
    fig.savefig(file,dpi=152,facecolor='white',metadata={'Software':'AlphaNIST'})
    plt.close(fig)


if __name__=='__main__':
    d,t,av,_,_=verify_report(Path(__file__).resolve().parent)
    chart(Path(sys.argv[1]),d,t,av)
