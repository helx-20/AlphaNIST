"""Raw five-bank rates and paired contrasts. Secondary apparent changes use a separate y-axis range."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FuncFormatter,MaxNLocator
import numpy as np
from aim_note import AGES,IDS,HEAD,LEGEND,EFFECTS,load,check


def render(dst,stats):
    rates=check(stats)[0].sum(0)/1024.
    ch='/usr/share/fonts/opentype/noto/NotoSansCJK-'
    font=lambda n,b=False:FontProperties(fname=ch+('Bold' if b else 'Regular')+'.ttc',size=n)
    ink='#142D48'
    sub='#52697E'
    hues={'P':'#243F5C','E':'#496C8C','G':'#B04738','I':'#24867A','J':'#007457','K':'#8665B0','L':'#643A96'}
    labels={'P':'不分裂','E':'仅选源','G':'直接线性项','I':'全维零目标','J':'全维建议','K':'方向零目标','L':'方向建议'}
    dots={'P':'s','E':'^','G':'D','I':'o','J':'o','K':'D','L':'D'}
    fig=plt.figure(figsize=(13.6,8.7),facecolor='white')
    gs=fig.add_gridspec(2,2,left=.079,right=.975,top=.764,bottom=.147,hspace=.54,wspace=.222)
    ax=[fig.add_subplot(gs[i]) for i in range(4)]
    def write(x,y,t,n=11,bold=False,color=sub):
        fig.text(x,y,t,fontproperties=font(n,bold),color=color,va='center')
    write(.045,.947,'动作建议设定目标后，五库成功率怎样变化？',20,True,ink)
    write(.046,.892,'共同起点 72 千轮    /    原噪声评测    /    每点 102,400 局    /    横轴为训练轮次（千轮），各图纵轴范围独立')
    for a,t in zip(ax,['七组安全成功率','建议减同类零目标，百分点','不含直接线性项 G 的六组','建议减不分裂，百分点'],strict=True):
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
        return a.plot(x,y,color=shade or hues[k],lw=1.9,ls='--' if k in 'IKE' else '-',
                      marker=dots[k],ms=5 if k=='P' else 4.5,
                      markerfacecolor='white' if k in 'IKE' else shade or hues[k],
                      markeredgewidth=1.2,label=lab)[0]
    hands=[]
    for i in LEGEND:
        k=IDS[i]
        name=k+'  '+labels[k]
        hands.append(path(ax[0],AGES,rates[i],k,name))
        if k not in 'G':
            path(ax[2],AGES,rates[i],k,name)
    for a in (ax[0],ax[2]):
        a.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}%'))
        a.margins(y=.1)
        a.set_ylim(max(0.,a.get_ylim()[0]),min(100.,a.get_ylim()[1]))
    fig.legend(handles=hands,ncol=7,loc='center',bbox_to_anchor=(.505,.833),frameon=False,
               prop=font(9.4),labelcolor=ink,columnspacing=1.4,handletextpad=.55)
    for a,terms,colors in ((ax[1],(0,1),('J','L')),(ax[3],(2,3),('J','L'))):
        a.axhline(0,color='#8096A9',lw=1.4,zorder=-1)
        for j,(i,k) in enumerate(zip(terms,colors,strict=True)):
            values=[stats['items'][f'{EFFECTS[i]}_{t}'] for t in AGES]
            x=np.asarray(AGES)+.16*(j-.5)
            y=np.asarray([d['pp'] for d in values])
            path(a,x,y,k,HEAD[i])
            valid=np.array([d['joint'] is not None for d in values])
            h=np.array([d['joint'][1]-d['pp'] if d['joint'] is not None else np.nan for d in values])
            a.errorbar(x[valid],y[valid],yerr=h[valid],fmt='none',ecolor=hues[k],elinewidth=1.15,capsize=2.6,alpha=.85)
        a.legend(loc='lower center',bbox_to_anchor=(.5,-.313),ncol=2,frameon=False,columnspacing=2.4,
                 prop=font(9),labelcolor=ink)
        a.margins(y=.105)
    write(.049,.051,'竖虚线分开两段训练。右图误差棒为 132 项同时 95% 区间，同一轮的标记略错开。区间只反映初态抽样，未含重新训练波动。',10)
    fig.savefig(dst,dpi=144,metadata={'Software':'AlphaNIST'})
    plt.close(fig)


if __name__=='__main__':
    assert len(sys.argv)==2
    render(Path(sys.argv[1]),load(Path(__file__).resolve().parent)[0])
