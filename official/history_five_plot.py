"""The two continuous series use identical four-checkpoint windows. Diamonds are raw."""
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
    cool={x['age']//1000:100*x['success']/N for x in d['cool']}
    end=max(*o,*g,*cool)
    ink='#122F42'
    gray='#5F7182'
    pale='#DDE6EB'
    blue='#2959B5'
    green='#007967'
    orange='#B64912'
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,
                         'lines.solid_capstyle':'round','axes.linewidth':0})
    fig=plt.figure(figsize=(13.6,9),facecolor='white')
    def label(x,y,s,size=13,c=ink,b=False,ha='left'):
        fig.text(x,y,s,ha=ha,va='center',fontsize=size,color=c,weight='bold' if b else 'normal')
    def legend(x,s,c,m='o'):
        y=.791
        if m!='D':
            fig.add_artist(Line2D([x,x+.032],[y,y],lw=2.7,color=c,transform=fig.transFigure))
        fig.add_artist(Line2D([x+.016],[y],color=c,marker=m,ms=8,mec='white',transform=fig.transFigure))
        label(x+.04,y,s,12.9,c,True)
    label(.05,.939,'AlphaNIST   /   五项任务测试平均成功率',22,ink,True)
    label(.95,.938,'固定五库   ·   每次测试 102,400 局',13.6,ink,True,'right')
    label(.05,.866,'每 1,000 轮取一个点。实线取最近四点的平均值，开头不足四点时取已有点。橙色菱形单独显示关熵收尾后的实测值。',13.0,gray)
    legend(.080,'官方 PPO（开熵）',blue)
    legend(.372,'风险重采样（开熵）',green,'s')
    legend(.705,'末千轮关熵（实测）',orange,'D')
    ax=fig.add_axes([.097,.208,.856,.51])
    ax.set_xlim(53.62,end+.39)
    step=1 if end<=76 else 2 if end<=101 else 5
    xticks=[54]+[i for i in range(55,end+1) if i%step==0]
    if end-xticks[-1]>=max(2,step//2):
        xticks.append(end)
    ax.set_xticks(xticks)
    ax.tick_params(length=0,pad=7,colors=gray,labelsize=12 if end<74 else 11.4)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=pale,lw=1)
    lo=math.floor(min(*o.values(),*g.values())*5)/5-.15
    top=math.ceil((max(*o.values(),*g.values(),*cool.values())+.16)*5)/5
    ax.set_ylim(lo,top)
    ax.set_yticks([i/5 for i in range(math.ceil(5*lo),math.floor(5*top)+1)])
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
    for a,y in cool.items():
        ax.plot(a,y,'D',color=orange,ms=10.7,mec='white',mew=1.1,zorder=7)
        right=a>=end-1
        mark(a,y,f'{y:.3f}%',orange,6 if right else 0,9,'right' if right else 'center')
    ax.plot(54,o[54],marker='o',mec=ink,mfc='white',mew=2.2,ms=11,zorder=7)
    ax.annotate('续训起点 54,000 轮',xy=(54,o[54]),
                xytext=(54.25,top-.39),ha='left',va='center',linespacing=1.5,
                arrowprops=dict(arrowstyle='-',color=ink,lw=1.3,shrinkB=8),fontsize=12.6,
                fontweight='bold',color=ink,zorder=8,bbox=dict(fc='white',ec='none',pad=1.6))
    a,b=max(o),max(g)
    mark(a,o[a],f'官方  {o[a]:.3f}%',blue,2,-13,'right' if end-a<2 else 'center')
    mark(b,g[b],f'重采样  {g[b]:.3f}%',green,5,13,'right' if end-b<3 else 'center')
    label(.526,.131,'训练轮次（千轮）',12.6,gray,False,'center')
    label(.05,.061,'两条曲线从 54,000 轮共同起算。重采样组定期更新风险模型，不做中途分裂。每次延长都从关熵前继续。',12.6,gray)
    fig.savefig(path,dpi=dpi,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    mode,out,*extra=sys.argv[1:]
    assert mode=='full'
    plot(verified(),out,int(extra[0]) if extra else 180)
