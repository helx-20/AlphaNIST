"""Display paired differences separately from the predeclared seven-point comparisons."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,FuncFormatter
from probe_note import load,cell,GROUPS,AGES,TEXT,PRIMARY

INK='#102f43'
SUB='#445f70'
TEAL='#057765'
NAVY='#2c6096'
ORANGE='#b54e13'
GRID='#dce5ec'


def series(a):
    rows=a['supplement']['items']
    out=[]
    for group in GROUPS:
        values=np.array([[rows[f'{group}_sprint_plain_{l}_{t}']['pp'] for t in AGES]
                        for l in ('native','scaled')])
        p=[a['primary']['items'][k] for k in PRIMARY if k.startswith(group+'_')]
        np.testing.assert_allclose([v['pp'] for v in p],
                    [values[1,:7].mean(),(values[1,:7]-values[0,:7]).mean()],atol=1e-11,rtol=0.)
        out.append((values,p))
    return out


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='both',colors=SUB,length=0,pad=6,labelsize=10)
    ax.set_axisbelow(True)


def make(a):
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.unicode_minus':False,
                         'text.color':INK,'axes.labelcolor':SUB,'axes.titlecolor':INK})
    fig=plt.figure(figsize=(13.2,8.0),facecolor='white')
    fig.text(.057,.922,'降低推理噪声后，新版分裂的相对表现',size=20,weight='bold')
    fig.text(.057,.866,'成功率差（百分点）  ·  新版分裂减不分裂  ·  正值表示新版成功率更高',size=11,color=SUB)
    legend=[Line2D([],[],lw=2.2,color=color,marker=m,ms=6,mec='white',label=name)
            for color,m,name in [(NAVY,'o','原噪声'),(TEAL,'D','六成噪声')]]
    fig.legend(handles=legend,loc='center right',bbox_to_anchor=(.963,.928),frameon=False,ncol=2)
    fig.text(.057,.382,'前七点平均差与变化',size=14,weight='bold')
    fig.text(.238,.383,'横线为四项同时 95% 区间，阴影内的第 80 千轮未参与计算',size=10.3,color=SUB)
    for j,((values,p),group) in enumerate(zip(series(a),GROUPS,strict=True)):
        left=.077+j*.476
        ax=fig.add_axes([left,.493,.398,.265])
        style(ax)
        ax.set_title(TEXT[group],loc='left',size=14,weight='bold',pad=12)
        ax.axvspan(79.5,80.48,color='#f2eee7',zorder=-3)
        ax.set_xlim(72.55,80.45)
        h=max(.04,float(abs(values).max())*1.22)
        ax.set_ylim(-h,h)
        ax.set_xticks(AGES)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6,symmetric=True,steps=[1,2,2.5,5,10]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:+.2f}' if abs(x)>1e-6 else '0'))
        ax.grid(axis='y',color=GRID,lw=.9)
        ax.axhline(0,color='#6e828e',lw=1.0,zorder=1)
        ax.set_xlabel('训练轮次（千轮）',fontsize=10,labelpad=6)
        for y,color,marker in zip(values,(NAVY,TEAL),('o','D'),strict=True):
            ax.plot(AGES,y,color=color,marker=marker,lw=2.15,ms=7,mec='white',mew=.85)
        for i,(row,name,color) in enumerate(zip(p,['六成下的差值','减噪后差值的变化'],[TEAL,ORANGE],strict=True)):
            y=.290-i*.105
            fig.text(left,y,name,color=color,size=10.5,weight='bold')
            fig.text(left+.394,y,cell(row),ha='right',size=10.5,color=INK)
            v=row['pp']
            bound=max([abs(k) for z in p for k in (z['joint'] or [z['pp']])]+[.005])*1.08
            bar=fig.add_axes([left,y-.052,.394,.043])
            bar.set_xlim(-bound,bound)
            bar.set_ylim(-1,1)
            bar.axis('off')
            bar.axhline(0,lw=.9,color=GRID)
            bar.axvline(0,lw=1,color='#758c99',ls=':')
            if row['joint'] is not None:
                bar.hlines(0,*row['joint'],lw=2.2,color=color)
                bar.vlines(row['joint'],-.33,.33,lw=1.25,color=color)
            bar.plot(v,0,'o',ms=8,mec='white',mew=1,color=color)
        fig.text(left,.113,f'−{bound:.3f}',fontsize=8.7,color=SUB)
        fig.text(left+.197,.113,'0',fontsize=8.7,color=SUB,ha='center')
        fig.text(left+.394,.113,f'+{bound:.3f}',fontsize=8.7,color=SUB,ha='right')
    fig.text(.057,.043,'每组每点 102,400 局，RJ45 占 20,480 局。两列纵轴与区间横轴分别定标。仅更改执行时各模型自身的噪声倍率，区间未计训练波动。',size=10,color=SUB)
    return fig


if __name__=='__main__':
    a,_=load(Path(sys.argv[1]))
    f=make(a)
    f.savefig(sys.argv[2],dpi=165,facecolor='white',metadata={'Software':'AlphaNIST'})
