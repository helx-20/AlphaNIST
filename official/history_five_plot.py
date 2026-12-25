"""Continuous open-entropy series with the same trailing four-checkpoint window."""
import math
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from history_window import file,collect,N

HERE=Path(__file__).resolve().parent


def verified():
    d,_=file('historyWindow72')
    args=(d[k][-1]['age']//1000 for k in ('official','risk','cool'))
    assert collect(*args)==d
    return d


def plot(d,path,dpi=180):
    def series(key):
        return {x['age']//1000:100*x['mean'] for x in d[key]}
    o=series('official')
    g=series('risk')
    end=max(*o,*g)
    common=min(max(o),max(g))
    gap=sum(x['success'] for x in d['risk'] if common-4<x['age']//1000<=common)
    gap-=sum(x['success'] for x in d['official'] if common-4<x['age']//1000<=common)
    assert abs(gap/4096-g[common]+o[common])<1.e-9
    ink='#122F42'
    gray='#5F7182'
    pale='#DDE6EB'
    blue='#2959B5'
    green='#007967'
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,
                         'lines.solid_capstyle':'round','axes.linewidth':0})
    fig=plt.figure(figsize=(13.6,9),facecolor='white')
    def label(x,y,s,size=13,c=ink,b=False,ha='left'):
        fig.text(x,y,s,ha=ha,va='center',fontsize=size,color=c,weight='bold' if b else 'normal')
    def legend(x,s,c,m='o'):
        y=.791
        fig.add_artist(Line2D([x,x+.032],[y,y],lw=2.7,color=c,transform=fig.transFigure))
        fig.add_artist(Line2D([x+.016],[y],color=c,marker=m,ms=8,mec='white',transform=fig.transFigure))
        label(x+.04,y,s,12.9,c,True)
    label(.05,.939,'AlphaNIST   /   开熵续训的五任务平均成功率',22,ink,True)
    label(.95,.938,'固定五库   ·   每次测试 102,400 局',13.6,ink,True,'right')
    label(.05,.866,'每 1,000 轮测试一次。每个点显示当轮和此前三个测试点的平均成功率，开头不足四点时取已有点。',13.0,gray)
    legend(.081,'官方 PPO',blue)
    legend(.270,'风险重采样（不分裂）',green,'s')
    label(.95,.791,f'第 {common*1000:,} 轮均值差   {gap/4096:+.3f} 个百分点',13.2,ink,True,'right')
    ax=fig.add_axes([.097,.208,.856,.51])
    ax.set_xlim(53.62,end+.39)
    step=1 if end<=76 else 2 if end<=101 else 5
    xticks=[54]+[i for i in range(55,end+1) if i%step==0]
    if end-xticks[-1]>=max(1,step//2):
        xticks.append(end)
    ax.set_xticks(xticks)
    ax.tick_params(length=0,pad=7,colors=gray,labelsize=12 if end<74 else 11.4)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=pale,lw=1)
    lo=math.floor((min(*o.values(),*g.values())-.09)*10)/10
    top=math.ceil((max(*o.values(),*g.values())+.10)*10)/10
    ax.set_ylim(lo,top)
    ax.set_yticks([i/10 for i in range(round(10*lo),round(10*top)+1,1 if top-lo<1.01 else 2)])
    ax.yaxis.set_major_formatter(PercentFormatter(100,1))
    ax.axhline(lo,color='#BACBD5',lw=1.15)
    ax.axvline(54,ls=(0,(3,3)),lw=1.3,c='#8FA2B1',zorder=1)
    def line(v,c,m,z):
        ax.plot(list(v),list(v.values()),c=c,lw=2.6,marker=m,ms=8.4 if end<80 else 6.6,
                mec='white',mew=1.15,zorder=z)
    def mark(x,y,s,c,dx=0,dy=9,ha='center',size=13.2):
        ax.annotate(s,xy=(x,y),xytext=(dx,dy),textcoords='offset points',ha=ha,
                    va='bottom' if dy>=0 else 'top',color=c,fontsize=size,fontweight='bold',zorder=9,
                    bbox=dict(fc='white',ec='none',alpha=.95,pad=.7))
    line({i:y for i,y in o.items() if i>=54},blue,'o',4)
    line({i:y for i,y in g.items() if i>=54},green,'s',5)
    ax.plot(54,o[54],marker='o',mec=ink,mfc='white',mew=2.2,ms=11,zorder=7)
    ax.annotate('续训起点 54,000 轮',xy=(54,o[54]),
                xytext=(54.3,top-.12),ha='left',va='center',linespacing=1.5,
                arrowprops=dict(arrowstyle='-',color=ink,lw=1.3,shrinkB=8),fontsize=12.6,
                fontweight='bold',color=ink,zorder=8,bbox=dict(fc='white',ec='none',pad=1.6))
    a,b=max(o),max(g)
    # Keep text boxes outside all nearby markers, including the one before an upswing.
    point_width=fig.get_figwidth()*72*ax.get_position().width/(end+.39-53.62)
    def annotate(v,x,title,color,above,span):
        spare=point_width*(end+.39-x)
        val=v[x]
        if spare>=span+15:
            mark(x,val,title,color,10,7 if above else -7,'left')
        else:
            n=math.ceil((span+8)/point_width)
            near=[y for t,y in v.items() if x-n<=t<=x]
            mark(x,max(near) if above else min(near),title,color,3,11 if above else -11,'right')
    annotate(o,a,f'官方  {a:,} 千轮  {o[a]:.3f}%',blue,False,155)
    annotate(g,b,f'重采样  {b:,} 千轮  {g[b]:.3f}%',green,True,174)
    label(.526,.131,'训练轮次（千轮）',12.6,gray,False,'center')
    label(.05,.061,'两组都保持熵系数 0.006。重采样组每 2,000 轮更新风险模型。均值差按同一窗口的重采样组减官方组计算。',12.6,gray)
    fig.savefig(path,dpi=dpi,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    mode,out,*extra=sys.argv[1:]
    assert mode=='full'
    plot(verified(),out,int(extra[0]) if extra else 180)
