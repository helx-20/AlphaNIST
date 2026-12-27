"""Raw five-bank rates and paired contrasts. Secondary apparent changes use a separate y-axis range."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FuncFormatter,MaxNLocator
import numpy as np
from focus_note import AGES,IDS,HEAD,LEGEND,EFFECTS,load,check


def render(dst,stats):
    rates=check(stats)[0].sum(0)/1024.
    ch='/usr/share/fonts/opentype/noto/NotoSansCJK-'
    font=lambda n,b=False:FontProperties(fname=ch+('Bold' if b else 'Regular')+'.ttc',size=n)
    ink='#142D48'
    sub='#52697E'
    hues={'P':'#234362','A':'#637F9F','C':'#775AA5','E':'#00806E','F':'#1C72BD','G':'#B24423','H':'#B44D87'}
    labels={'P':'不分裂','A':'风险','C':'风险加成败差','E':'动作','F':'动作加成败差','G':'动作加线性项','H':'风险加线性项'}
    dots={'P':'s','A':'o','C':'D','E':'o','F':'D','G':'o','H':'D'}
    fig=plt.figure(figsize=(13.6,8.7),facecolor='white')
    gs=fig.add_gridspec(2,2,left=.079,right=.975,top=.764,bottom=.147,hspace=.54,wspace=.222)
    ax=[fig.add_subplot(gs[i]) for i in range(4)]
    def write(x,y,t,n=11,bold=False,color=sub):
        fig.text(x,y,t,fontproperties=font(n,bold),color=color,va='center')
    write(.045,.947,'单轨迹动作信息用于续训，五库成功率如何变化？',20,True,ink)
    write(.046,.892,'共同起点 72 千轮    /    原噪声评测    /    每点 102,400 局    /    横轴为训练轮次（千轮），上下两行纵轴范围不同')
    for a,t in zip(ax,['七组安全成功率','三项主比较，百分点','未加线性动作项的五组','选源与成败差的影响，百分点'],strict=True):
        a.set_xlim(72.5,80.5)
        a.set_xticks(AGES)
        a.tick_params(axis='both',labelsize=9.5,colors=sub,length=0,pad=5)
        a.set_axisbelow(True)
        a.yaxis.grid(True,color='#DDE6EE',linewidth=.8)
        a.yaxis.set_major_locator(MaxNLocator(5))
        a.axvline(76.5,color='#9CB0BF',linestyle=':',linewidth=1.2,zorder=-1)
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_title(t,loc='left',pad=12,color=ink,fontproperties=font(12.5,True))
    def path(a,x,y,k,lab,shade=None):
        return a.plot(x,y,color=shade or hues[k],lw=1.9,ls='--' if k in 'ACH' else '-',
                      marker=dots[k],ms=5 if k=='P' else 4.5,
                      markerfacecolor='white' if k in 'ACH' else shade or hues[k],
                      markeredgewidth=1.2,label=lab)[0]
    hands=[]
    for i in LEGEND:
        k=IDS[i]
        name=k+'  '+labels[k]
        hands.append(path(ax[0],AGES,rates[i],k,name))
        if k not in 'GH':
            path(ax[2],AGES,rates[i],k,name)
    for a in (ax[0],ax[2]):
        a.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}%'))
        a.margins(y=.1)
        a.set_ylim(max(0.,a.get_ylim()[0]),min(100.,a.get_ylim()[1]))
    fig.legend(handles=hands,ncol=7,loc='center',bbox_to_anchor=(.505,.833),frameon=False,
               prop=font(9.4),labelcolor=ink,columnspacing=1.4,handletextpad=.55)
    for a,terms,colors in ((ax[1],(0,1,2),('E','G','H')),(ax[3],(0,5,10),('E','F','C'))):
        a.axhline(0,color='#8096A9',lw=1.4,zorder=-1)
        for j,(i,k) in enumerate(zip(terms,colors,strict=True)):
            values=[stats['items'][f'{EFFECTS[i]}_{t}'] for t in AGES]
            x=np.asarray(AGES)+.15*(j-1)
            y=np.asarray([d['pp'] for d in values])
            path(a,x,y,k,HEAD[i])
            valid=np.array([d['joint'] is not None for d in values])
            h=np.array([d['joint'][1]-d['pp'] if d['joint'] is not None else np.nan for d in values])
            a.errorbar(x[valid],y[valid],yerr=h[valid],fmt='none',ecolor=hues[k],elinewidth=1.15,capsize=2.6,alpha=.85)
        a.legend(loc='lower center',bbox_to_anchor=(.5,-.313),ncol=3,frameon=False,columnspacing=2.4,
                 prop=font(9),labelcolor=ink)
        a.margins(y=.105)
    write(.049,.051,'竖虚线分开两段训练。右图误差棒为 132 项同时 95% 区间，同一轮的标记略错开。区间只反映初态抽样，未含重新训练波动。',10)
    fig.savefig(dst,dpi=144,metadata={'Software':'AlphaNIST'})
    plt.close(fig)


if __name__=='__main__':
    assert len(sys.argv)==2
    render(Path(sys.argv[1]),load(Path(__file__).resolve().parent)[0])
