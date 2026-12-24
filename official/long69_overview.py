"""Compare only the extended arms at the same training budget; show cooldown on its own scale."""
from pathlib import Path
import sys
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter,MaxNLocator
import numpy as np
from long69_panel import LABELS,read,line,KINDS

STYLE=dict(moreplain=('#086f68','o'),moretree=('#b3521c','s'),moreflat=('#405c97','^'),span=('#7e4e87','D'))


def draw(data,path):
    assert list(data)==list(KINDS[:len(data)]) and 2<=len(data)<=4
    x=np.arange(64,70)
    y={k:np.asarray(a)/1024 for k,a in data.items()}
    assert all(a.shape==x.shape and np.isfinite(a).all() and a.min()>=0 and a.max()<=100 for a in y.values())
    ink='#123148'
    tone='#4b6577'
    paper='white'
    grid='#d8e3ea'
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
    fig=plt.figure(figsize=(13.6,6.9),facecolor=paper)
    def txt(x,y,s,size=11,c=ink,bold=False,ha='left'):
        fig.text(x,y,s,size=size,color=c,weight='bold' if bold else 'normal',va='center',ha=ha)
    txt(.052,.924,'延长到第 69,000 轮的五任务平均成功率',21,ink,True)
    note='大库各组最后 1,000 轮关熵。'+('官方组全程开熵。' if 'span' in data else '')
    txt(.053,.848,'每个检查点 102,400 局。左图至 68,000 轮，右图为 69,000 轮。'+note,11.5,tone)
    for j,k in enumerate(data):
        color,marker=STYLE[k]
        x0=.054+.226*j
        fig.add_artist(Line2D([x0,x0+.031],[.763,.763],color=color,lw=2.2,transform=fig.transFigure))
        fig.add_artist(Line2D([x0+.0155],[.763],marker=marker,ms=7,color=color,transform=fig.transFigure))
        txt(x0+.042,.763,LABELS[k],11.6,color,True)
    a=fig.add_axes([.112,.199,.487,.476])
    b=fig.add_axes([.726,.199,.183,.476],facecolor='#eff5f7')
    for ax in (a,b):
        ax.tick_params(colors=tone,length=0,labelsize=10.25,pad=8)
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',color=grid,lw=.8)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=2))
        ax.yaxis.set_major_locator(MaxNLocator(6,steps=[1,2,2.5,5,10]))
    a.set_xlim(63.8,68.2)
    a.set_xticks(x[:-1],labels=[f'{i},000' for i in x[:-1]])
    b.set_xlim(-.55,len(data)-.45)
    b.set_xticks([])
    b.set_xlabel('69,000',color=tone,size=10.25,labelpad=9)
    for j,(k,v) in enumerate(y.items()):
        color,marker=STYLE[k]
        a.plot(x[:-1],v[:-1],color=color,lw=2.1,ms=7.4,marker=marker,mec=paper,mew=.9,zorder=3)
        b.plot(j,v[-1],color=color,ms=9,marker=marker,mec=paper,mew=1.2,zorder=4)
        b.annotate(f'{v[-1]:.3f}%',(j,v[-1]),xytext=(0,10),textcoords='offset points',ha='center',size=9.5,
                   fontweight='bold',color=color,zorder=5)
    for ax,v in [(a,np.stack(list(y.values()))[:,:-1]),(b,np.stack(list(y.values()))[:,-1])]:
        pad=max(.06,.23*(v.max()-v.min()))
        ax.set_ylim(v.min()-pad,min(100.,v.max()+pad*1.45))
    txt(.052,.090,'两图纵轴范围不同。只展示延长训练，原来关熵收尾的 65,000 轮另列于表格。',10.4,tone)
    txt(.052,.044,'每组只训练一次。差值与配对区间见表，区间未计入训练随机性。',10.4,tone)
    fig.savefig(path,dpi=148,facecolor=paper)
    plt.close(fig)


def run(folder,which,path):
    _,d,_,common=read(folder,which)
    data={m:[common[line(m,t)][2]['clean'] for t in range(64,70)] for m in d['group']}
    draw(data,path)


if __name__=='__main__':
    run(Path(__file__).resolve().parent,sys.argv[1],sys.argv[2])
