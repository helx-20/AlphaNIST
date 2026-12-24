"""Show measured checkpoints only. Draw the original cooldown as a separate branch."""
from pathlib import Path
import sys
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
from matplotlib.lines import Line2D
import numpy as np
from long69_note import LABELS,PREVIOUS,series,key


def plot(kind,rows,old,dest,preview=False):
    start=59 if kind=='span' else 64
    end=max(rows)
    assert list(rows)==list(range(start,end+1)) and start<end<=69
    assert (old is None)==(start==59)
    for v in list(rows.values())+([old] if old else []):
        assert v['clean']+v['safety']+v['timeout']==102400
    x=np.array(list(rows))
    closed=end==69 and kind!='span'
    ink='#153348'
    tone='#415f71'
    grid='#dae5eb'
    main='#056a74'
    colors={'safety':'#ae4b19','timeout':'#5f58a4'}
    line='#627c8f'
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
    fig=plt.figure(figsize=(12.8,8.4),facecolor='white')
    def label(x,y,s,size=11,c=ink,b=False,ha='left'):
        fig.text(x,y,s,ha=ha,va='center',fontsize=size,color=c,weight='bold' if b else 'normal')
    label(.058,.948,('绘图测试 · ' if preview else '')+LABELS[kind]+'的延长训练',21,ink,True)
    label(.942,.944,f'{end},000 轮    {rows[end]["clean"]/1024:.3f}%',15,main,True,'right')
    label(.059,.897,'同一套五库，每个点 102,400 局，五项任务等权。各点使用当轮策略单独执行。',11,tone)
    label(.059,.831,'成功率',13,main,True)
    if old:
        fig.add_artist(Line2D([.615,.656],[.83,.83],color=line,lw=1.5,ls='--',transform=fig.transFigure))
        fig.add_artist(Line2D([.656],[.83],color=line,marker='D',ms=6,mfc='white',transform=fig.transFigure))
        label(.67,.83,'原训练在 65,000 轮关熵收尾',11,tone)
    a=fig.add_axes([.121,.523,.812,.263])
    b=fig.add_axes([.121,.169,.812,.22])
    label(.059,.447,'失败局数',13,ink,True)
    for j,(metric,title) in enumerate([('safety','安全失败'),('timeout','纯超时')]):
        c=colors[metric]
        left=.239+.165*j
        fig.add_artist(Line2D([left,left+.035],[.447,.447],color=c,lw=2.25,transform=fig.transFigure))
        fig.add_artist(Line2D([left+.0175],[.447],color=c,marker=('o','s')[j],ms=6,transform=fig.transFigure))
        label(left+.046,.447,title,11,c,True)
    for ax in (a,b):
        ax.set_xlim(start-.19,end+.2)
        ax.set_xticks(x,labels=[f'{t},000' for t in x])
        ax.tick_params(length=0,pad=7,colors=tone,labelsize=10.3)
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',color=grid,lw=.8)
        ax.set_axisbelow(True)
        if closed:
            ax.axvspan(68,69.19,color='#e4f1f3',zorder=0,lw=0)
    for metric,ax,c,marker in [('clean',a,main,'o'),('safety',b,colors['safety'],'o'),('timeout',b,colors['timeout'],'s')]:
        divisor=1024 if metric=='clean' else 1
        y=np.array([v[metric] for v in rows.values()])/divisor
        if old:
            ax.plot([64,65],[y[0],old[metric]/divisor],color=c,ls=(0,(3,2)),lw=1.6,zorder=2)
            ax.plot([65],[old[metric]/divisor],ls='none',marker='D',ms=8,mew=1.5,mfc='white',mec=c,zorder=3)
        ax.plot(x,y,color=c,lw=2.3,marker=marker,ms=7,mec='white',mew=.9,zorder=4)
    values=[v['clean']/1024 for v in rows.values()]+([old['clean']/1024] if old else [])
    pad=max(.035,(max(values)-min(values))*.16)
    a.set_ylim(min(values)-pad,min(100,max(values)+pad))
    a.yaxis.set_major_locator(MaxNLocator(5,steps=[1,2,2.5,5,10]))
    a.yaxis.set_major_formatter(PercentFormatter(100,decimals=2))
    b.set_ylim(0,b.get_ylim()[1]*1.1)
    b.yaxis.set_major_locator(MaxNLocator(5,integer=True))
    line1=f'从 {start},000 轮重新启动仿真，恢复该组策略与优化器。'
    if kind=='span':
        line1+='官方组全程开熵，熵系数为 0.006。'
    else:
        line1+='底纹为关熵的最后 1,000 轮。' if closed else '续训段仍在开熵，计划完成 68,000 轮后关熵训练 1,000 轮。'
    label(.059,.078,line1,10.5,tone)
    label(.059,.04,'成功、安全失败和纯超时三类互斥。各组仅训练一次，曲线不反映更换训练种子产生的波动。',10.5,tone)
    fig.savefig(dest,dpi=148,facecolor='white')
    plt.close(fig)


def run(folder,kind,last,dest):
    start,first,rows,s=series(folder,kind,last)
    values={start//1000:s[first][2]}
    for age in rows:
        values[age//1000]=s[key(kind,age)][2]
    old=None if kind=='span' else s[PREVIOUS[kind]+'65'][2]
    plot(kind,values,old,dest)


if __name__=='__main__':
    run(Path(__file__).resolve().parent,sys.argv[1],int(sys.argv[2]),sys.argv[3])
