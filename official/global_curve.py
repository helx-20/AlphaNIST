"""Render five equal-task means and the within-pair contrast at each completed checkpoint."""
import math
from pathlib import Path
import sys
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np
from global_progress import records


def chart(folder,end,dest):
    data=list(records(folder,end))
    assert end in (58,59)
    ages=[t for t,_,_ in data]
    curves={}
    contrasts={}
    for key in ('adaptive','poolplain','pooltree','flowplain','flowtree'):
        curves[key]=[100823/1024]+[r['counts'][key]['clean']/1024 for _,_,r in data]
    for stem in ('pool','flow'):
        diffs=[]
        for i,(_,_,r) in enumerate(data,1):
            c=r['pairs'][stem+'tree_minus_'+stem+'plain']['outcomes']['clean']
            d=c['macro']
            val=d['pp']
            assert abs(curves[stem+'tree'][i]-curves[stem+'plain'][i]-val)<1.e-9
            assert abs(val-c['net']/1024)<1.e-9 and d['interval'][0]<=val<=d['interval'][1]
            diffs.append((val,*d['interval'],c['net']))
        contrasts[stem]=np.array(diffs)
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
    navy='#163047'
    muted='#526779'
    grid='#dce5ea'
    plain,tree,official='#006D76','#B94D28','#737F91'
    fig=plt.figure(figsize=(12.6,8.3),facecolor='white')
    def label(x,y,s,size=11,weight='normal',color=navy):
        return fig.text(x,y,s,fontsize=size,ha='left',va='center',color=color,weight=weight)
    label(.046,.944,'全库初态重采样，加入跨任务分裂后怎么样？',21,'bold')
    label(.047,.889,'同一起点和训练预算。每个点用同一套五库评测，共 102,400 局，五任务等权。',11.5,color=muted)
    keys=[('只重采初态',plain,'o','-'),('再加 2% 分裂',tree,'s','-'),('官方续训',official,None,'--')]
    handles=[Line2D([0],[0],label=name,marker=sym,ls=ls,color=c,lw=2.1,markersize=5) for name,c,sym,ls in keys]
    fig.legend(handles=handles,ncol=3,loc='center',bbox_to_anchor=(.5,.830),frameon=False,fontsize=11.3,
               labelcolor=navy,columnspacing=3.4)
    all_y=np.array(list(curves.values()))
    lo,hi=all_y.min(),all_y.max()
    pad=max(.04,(hi-lo)*.14)
    both=np.concatenate(list(contrasts.values()))
    extent=math.ceil(10*np.max(np.abs(both[:,:3])))/10
    gap=max(.05,extent*.40)
    for j,(stem,title) in enumerate([('pool','固定 criticality'),('flow','56,000 和 58,000 轮更新 criticality')]):
        left=.094+j*.484
        x=[54,*ages]
        upper=fig.add_axes([left,.498,.378,.250])
        lower=fig.add_axes([left,.173,.378,.198])
        upper.set_title(title+'  ·  成功率（%）',loc='left',size=13,pad=11,weight='bold',color=navy)
        upper.set_ylim(lo-pad,hi+pad)
        upper.yaxis.set_major_locator(MaxNLocator(6,steps=[1,2,2.5,5,10]))
        upper.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        upper.plot(x,curves['adaptive'],color=official,ls='--',lw=1.8,zorder=2)
        for suffix,c,shape in [('plain',plain,'o'),('tree',tree,'s')]:
            upper.plot(x,curves[stem+suffix],color=c,lw=2.15,marker=shape,markersize=6,markeredgewidth=.8,
                       markeredgecolor='white',zorder=4)
        lower.set_title('加分裂后的成功率差（百分点）',loc='left',size=12,pad=10,weight='bold',color=navy)
        lower.set_ylim(-extent-gap,extent+gap)
        lower.yaxis.set_major_locator(MaxNLocator(5,symmetric=True))
        lower.yaxis.set_major_formatter(FormatStrFormatter('%+.2f'))
        lower.axhline(0,color='#7995A6',lw=1.2)
        lower.scatter([54],[0],color=official,s=22,zorder=3)
        lower.annotate('起点',(54,0),xytext=(0,7),textcoords='offset points',size=9.5,ha='center',color=muted)
        for t,(v,l,h,count) in zip(ages,contrasts[stem],strict=True):
            color=plain if v>0 else tree
            lower.errorbar(t,v,[[v-l],[h-v]],fmt='o',color=color,markersize=6,elinewidth=2,capsize=5,
                           capthick=1.7,zorder=4)
            lower.annotate(f'{count:+,.0f}',(t,h if v>=0 else l),xytext=(0,5 if v>=0 else -5),
                           textcoords='offset points',size=10.6,ha='center',va='bottom' if v>=0 else 'top',
                           weight='bold',color=color)
        for ax in (upper,lower):
            if end==59:
                ax.axvspan(58,59.25,color='#FFF2D8',lw=0,zorder=-3)
            ax.set_xticks(x)
            ax.set_xlim(53.75,end+.25)
            ax.grid(axis='y',color=grid,lw=.75)
            ax.set_axisbelow(True)
            ax.tick_params(axis='both',colors=muted,length=0,pad=5,labelsize=10)
            for v in ax.spines.values():
                v.set_visible(False)
    label(.046,.095,'横轴为训练轮数（千）。'+('浅色区为最后 1,000 轮关熵阶段，官方续训仍开熵。' if end==59 else '')+
          '下图数字为多成功的局数，负值表示减少。',10.4,color=muted)
    label(.046,.048,'误差线为按初态槽配对重抽的 95% 区间。每个方案只训练一次，截至第 56,000 轮，两列使用相同的抽样规则。',10.4,color=muted)
    fig.savefig(dest,dpi=145,metadata={'Title':'AlphaNIST 全库重采样与跨任务分裂'})
    plt.close(fig)


if __name__=='__main__':
    assert len(sys.argv)==3
    chart(Path(__file__).parent,int(sys.argv[1]),Path(sys.argv[2]))
