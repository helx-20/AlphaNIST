"""Plot equal-budget exposure and identical-draw coverage of the frozen 54k policy."""
from pathlib import Path
import json
import sys
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
from state_risk import digest

INK='#142D3D'
MUTED='#405D6B'
TEAL='#00776D'
COPPER='#B85427'
TINT='#E0E9EC'
ROOT=Path(__file__).resolve().parent


def series():
    a=ROOT/'pressure63.json'
    b=ROOT/'pressureShared63.json'
    data=json.loads(a.read_bytes())
    row=json.loads(b.read_bytes())
    assert row['reference']==digest(a) and row['shared_full_horizon']==[290022,290576]
    x=[]
    for k in ('0','200','100','50'):
        p=data['diagnostics'][k]
        q=row['groups'][k]
        assert p['steps']==52428800 and p['failed']==p['distinct']+p['repeat']
        assert p['failure_slots']==q['all_draws']['failed_slots']
        assert q['matched']['starts']==sum(row['shared_full_horizon'])
        x.append((p['distinct'],p['failed'],q['matched']['failed_slots'],p['failure_slots']))
    v=np.asarray(x)
    assert v[-1,2]-v[0,2]==562 and v[-1,3]-v[0,3]==-588
    return v.T


def plot(dest):
    unique,failed,shared,all_slots=series()
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'text.color':INK,
                         'font.size':11,'axes.labelcolor':MUTED,'xtick.color':MUTED,'ytick.color':INK})
    fig,axes=plt.subplots(1,2,figsize=(13.8,6.7),facecolor='white')
    fig.subplots_adjust(left=.094,right=.966,bottom=.25,top=.70,wspace=.30)
    def line(x,y,msg,size=11,color=INK,weight='normal'):
        fig.text(x,y,msg,color=color,size=size,weight=weight,va='center')
    line(.045,.926,'分裂多采到了失败路径，但同样步数下覆盖的失败初态更少',20,INK,'bold')
    line(.045,.852,'冻结官方 54,000 轮策略　｜　五个任务共用 262,144 个初态　｜　每种设置 52,428,800 个仿真步',11.5,MUTED)
    y=np.arange(4)
    labels=['不分裂','0.5%','1%','2%']
    for j,ax in enumerate(axes):
        ax.set_axisbelow(True)
        ax.set_yticks(y,labels)
        ax.set_ylim(3.55,-.55)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis='both',length=0,pad=8)
        ax.grid(axis='x',color=TINT,linewidth=.8)
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.set_title(['A　失败路径和出现失败的开局','B　出现失败的不同初态槽'][j],
                     loc='left',fontsize=13.5,pad=28,weight='bold')
    a,b=axes
    a.set_xlim(0,35200)
    a.set_xticks([0,10000,20000,30000])
    a.barh(y,unique,color=TEAL,height=.49,label='出现失败的开局')
    a.barh(y,failed-unique,left=unique,color=COPPER,height=.49,label='同一开局的重复失败')
    for i,(n,f) in enumerate(zip(unique,failed,strict=True)):
        a.text(n-530,i,f'{n:,}',va='center',ha='right',color='white',fontsize=10,weight='bold')
        if f>n:
            a.text(f+360,i,f'{f:,}',va='center',ha='left',color=INK,fontsize=10.5,weight='bold')
    b.set_xlim(13250,15370)
    b.set_xticks([13500,14000,14500,15000])
    b.plot(shared,y,'o-',lw=2,color=TEAL,ms=7,label='相同开局数')
    b.plot(all_slots,y,'s--',lw=2,color=COPPER,ms=6,label='相同仿真步数')
    for i,(m,n) in enumerate(zip(shared,all_slots,strict=True)):
        b.text(m-48,i,f'{m:,}',color=TEAL,va='center',ha='right',fontsize=10.5,weight='bold')
        b.text(n+48,i,f'{n:,}',color=COPPER,va='center',ha='left',fontsize=10.5,weight='bold')
    for ax in axes:
        ax.legend(loc='upper left',bbox_to_anchor=(0.,1.078),ncol=2,frameon=False,borderaxespad=0.,
                  columnspacing=1.4,fontsize=10)
    line(.045,.135,'2% 分裂在相同的 580,598 次开局中多覆盖 562 个失败初态。固定步数后，不分裂能多抽 72,939 次，最终多覆盖 588 个。',11.6,INK,'bold')
    line(.045,.066,'纵轴为每 8 步选作分裂来源的候选比例。开局按重置次数算，同一初态可以被多次抽到。这里没有更新策略。',10.4,MUTED)
    fig.savefig(dest,dpi=150,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(Path(sys.argv[1]))
