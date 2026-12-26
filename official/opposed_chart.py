"""Success by checkpoint above and predeclared 95% simultaneous contrasts below."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,FuncFormatter
from opposed_note import load,check,counts,TEXT
from opposed_stats import AGES,LEVELS,REF,METHODS

INK='#173047'
SUB='#495e6f'
GRID='#dce4eb'
COLOR={'sprint':'#a84f14','plain':'#3767a6','opposed':'#017767'}
SHAPE={'sprint':'D','plain':'s','opposed':'o'}


def style(ax):
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='both',length=0,pad=6,labelsize=10,colors=SUB)


def make(a):
    check(a)
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.unicode_minus':False,
                         'text.color':INK,'axes.labelcolor':SUB,'axes.titlecolor':INK})
    fig=plt.figure(figsize=(13.8,8.5),facecolor='white')
    fig.text(.054,.932,'分裂后两路的动作噪声一正一反，成功率怎么变？',size=20,weight='bold')
    fig.text(.054,.889,'同一 72,000 轮起点  /  动态风险重采样  /  每千轮各 2.62 亿仿真步  /  五任务等权',size=11,color=SUB)
    order=['opposed','sprint','plain']
    handles=[Line2D([0],[0],marker=SHAPE[m],label=TEXT[m],color=COLOR[m],lw=2,
                    markersize=6,markeredgecolor='white',markeredgewidth=1) for m in order]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.967,.966),ncol=3,
               frameon=False,handlelength=1.75,columnspacing=1.25,fontsize=11)
    curves=counts(a)[0].sum(0)/1024.
    for i,l in enumerate(LEVELS):
        left=[.082,.557][i]
        ax=fig.add_axes([left,.54,.397,.248])
        style(ax)
        ax.grid(axis='y',color=GRID,lw=.85)
        fig.text(left-.029,.817,['原噪声','六成噪声'][i]+'   ·   五任务平均成功率',weight='bold',size=12.5)
        for m in reversed(order):
            y=curves[i,METHODS.index(m)]
            ax.plot(AGES,y,color=COLOR[m],marker=SHAPE[m],lw=2.6 if m=='opposed' else 1.8,ms=7,
                    mec='white',mew=1.1,alpha=1 if m=='opposed' else .93)
        scale=max(.08,float(np.ptp(curves[i])))
        ax.set_ylim(curves[i].min()-.18*scale,curves[i].max()+.18*scale)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:.2f}%'))
        ax.set_xticks(AGES)
        ax.set_xlim(72.7,80.3)
        ax.set_xlabel('轮次（千轮）',size=10,labelpad=4)
    fig.text(.054,.408,'反向配对减对照',weight='bold',size=13)
    fig.text(.198,.409,'横线为 44 项同时 95% 区间，右侧表示反向配对更高。每列单独定标。',size=10.4,color=SUB)
    groups=[(l,m) for l in LEVELS for m in REF]
    pos=[3.2,2.2,1.,0.]
    for i,(k,title) in enumerate([('mean','八点平均差'),('slope','每千轮斜率差'),('shift','后四点与前四点的差值变化')]):
        left=.205+i*.262
        w=.218
        ax=fig.add_axes([left,.143,w,.166])
        style(ax)
        fig.text(left+w/2,.335,title+'（百分点）',size=10.3,weight='bold',ha='center')
        ax.set_ylim(-.5,3.7)
        ax.axhspan(-.5,1.6,color='#f3f6fa',zorder=0)
        ax.set_yticks([])
        rows=[a['items'][f'{l}_{m}_{k}'] for l,m in groups]
        bound=max(.001,1.1*max(abs(x) for r in rows for x in (r['joint'] or [r['pp']])))
        ax.set_xlim(-bound,bound)
        ax.set_xticks([-bound,0,bound],[f'−{bound:.3f}','0',f'+{bound:.3f}'])
        ax.axvline(0,lw=1,color='#758c9c',ls=(0,(3,2)))
        for (l,m),y,r in zip(groups,pos,rows,strict=True):
            c=COLOR[m]
            if i==0:
                fig.text(.054,.143+.166*(y+.5)/4.2,TEXT[l]+'  /  '+TEXT[m],color=SUB,va='center',size=10.2)
            if r['joint'] is not None:
                ax.hlines(y,*r['joint'],lw=2.35,color=c)
            ax.plot(r['pp'],y,marker=SHAPE[m],color=c,mec='white',mew=.95,ms=7)
    fig.text(.054,.039,'每组每点 102,400 局。两张曲线图的纵轴分别定标。六成指各模型自己的动作标准差乘 0.6。区间未覆盖重新训练的波动。',
             size=10.4,color=SUB)
    return fig


if __name__=='__main__':
    a=load(Path(sys.argv[1]))
    f=make(a)
    f.savefig(sys.argv[2],dpi=165,facecolor='white',metadata={'Software':'AlphaNIST'})
