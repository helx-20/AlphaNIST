"""Two matched learning curves, then all eleven registered summary comparisons."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FuncFormatter
from matplotlib.lines import Line2D
import numpy as np

from action_note import HEAD,KEYS,EFFECTS,AGES,check,load

COLORS=('#986f44','#566b83','#3368a2','#137e81','#ba631a','#963569')
TEXT=('原分裂','不分裂','A 独立','B 共享','C 独立加成败差','D 共享加成败差')
GRID='#dce5eb'
SHADE='#f2f6f8'
INK='#162e41'
SUB='#40576c'


def blank(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both',length=0,pad=6,labelsize=10.5,colors=SUB)


def legend(i):
    return dict(c=COLORS[i],marker=('D','s','o','o','^','^')[i],ms=7,mew=1,
                mec='white',lw=1.8 if i<2 else 2.5,ls=(0,(4,3)) if i==1 else '-')


def curves(fig,rates):
    # The same scale, checkpoint grid and control curve in both panels.
    m,M=rates[1:].min(),rates[1:].max()
    margin=max((M-m)*.11,.01)
    for i,(title,v) in enumerate((('后段独立抽动作',(1,2,4)),('后段共用噪声',(1,3,5)))):
        left=.085+.483*i
        ax=fig.add_axes([left,.651,.39,.197])
        blank(ax)
        fig.text(left-.022,.908,title,color=INK,fontsize=13.5,weight='bold',va='center')
        handles=[Line2D([0],[0],label=TEXT[j],**legend(j)) for j in v]
        fig.legend(handles=handles,loc='center left',bbox_to_anchor=(left-.029,.871),ncol=3,
                   fontsize=10.5,frameon=False,columnspacing=1.6,handlelength=2,handletextpad=.7)
        ax.set_xlim(72.72,80.28)
        ax.set_ylim(m-margin,M+margin)
        ax.set_xticks(AGES)
        ax.set_xlabel('训练轮次（千轮）',labelpad=5)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,j:f'{x:.2f}%'))
        ax.grid(axis='y',lw=.7,color=GRID)
        for j in v:
            ax.plot(AGES,rates[j],**legend(j))


def forest(fig,stats):
    fig.text(.061,.558,'八点配对比较',size=14,weight='bold')
    fig.text(.206,.558,'圆点为估计值，横线为同时 95% 区间。正值表示左侧方法更高。各列刻度不同。',size=11,color=SUB)
    ticks=np.arange(len(HEAD))
    colors=[COLORS[5],COLORS[5],COLORS[4],COLORS[5],COLORS[5],COLORS[3],SUB,
            COLORS[2],COLORS[2],COLORS[3],COLORS[4]]
    for j,(metric,label) in enumerate(zip(KEYS,('平均差（百分点）','斜率差（百分点 / 千轮）','后四点差减前四点差（百分点）'),strict=True)):
        left=.177+.27*j
        ax=fig.add_axes([left,.128,.245,.361])
        blank(ax)
        ax.set_ylim(len(ticks)-.5,-.5)
        ax.set_yticks([])
        vec=[stats['items'][m+'_'+metric] for m in EFFECTS]
        for i in range(0,len(ticks),2):
            ax.axhspan(i-.46,i+.46,color=SHADE,zorder=0)
        ax.set_title(label,pad=10,fontsize=11.5,weight='bold')
        vmax=max([abs(x) for cell in vec for x in (cell['joint'] or [cell['pp']])]+[1.e-4])
        span=vmax*1.11
        ax.set_xlim(-span,span)
        want=.91*span
        base=10.**np.floor(np.log10(want))
        edge=max(h*base for h in (1,1.25,1.5,2,2.5,3,4,5,6,7,8,9) if h*base<=want)
        ax.set_xticks(np.array([-1.,-.5,0.,.5,1.])*edge)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,j:'0' if abs(x)<1.e-10 else f'{x:+.3f}'))
        ax.tick_params(axis='x',labelsize=9.5)
        ax.axvline(0,lw=1.2,ls='--',color='#8195a4')
        for i,(m,d) in enumerate(zip(HEAD,vec,strict=True)):
            if not j:
                ax.text(-1.115*span,i,m,color=INK,fontsize=11,ha='right',va='center')
            if d['joint'] is not None:
                ax.hlines(i,*d['joint'],lw=2.15,color=colors[i])
                ax.vlines(d['joint'],i-.10,i+.10,lw=1.2,color=colors[i])
            ax.plot(d['pp'],i,'o',ms=7,mec='white',mew=1,color=colors[i])
    fig.text(.061,.065,'原分裂用预计净收益选源，A 至 D 用风险居中选源。交互项 = (D − B) − (C − A)。配对区间同时覆盖 121 项。',size=10.5,color=SUB)
    fig.text(.061,.036,'每组仅一次训练。区间只覆盖相同测试初态的抽样波动，不包含重训差异。各模型保留自己的原始动作噪声。',size=10.5,color=SUB)


def make(stats):
    rates=check(stats)[0].sum(0)/1024.
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,
                         'text.color':INK,'axes.labelcolor':SUB,'axes.titlecolor':INK})
    f=plt.figure(figsize=(14.2,10.8),facecolor='white')
    f.text(.061,.953,'同状态分裂后，用两路成败差训练前八步能提高成功率吗？',size=18.5,weight='bold')
    f.text(.965,.954,'五库平均成功率  /  每点 102,400 局',size=11,color=SUB,ha='right')
    curves(f,rates)
    forest(f,stats)
    return f


if __name__=='__main__':
    fig=make(load(Path(sys.argv[1]))[0])
    fig.savefig(sys.argv[2],dpi=145,facecolor='white',metadata={'Software':'AlphaNIST'})
