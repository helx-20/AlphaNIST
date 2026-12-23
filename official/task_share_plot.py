"""Compare the measured start and step shares with paired fixed-suite differences."""
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from fixed_five import verify,TASKS


ROWS=(('ordinary',0,'均匀'),('tasklight',25,'均匀'),('bytask',50,'均匀'),('taskheavy',75,'均匀'),
      ('bandtotal',0,'风险分档'),('halftask',25,'风险分档'),('nested',50,'风险分档'),('weaklong',0,'长历史'))
INK='#122E41'
SLATE='#476073'
TEAL='#006F6A'
ORANGE='#B45017'
LINE='#D9E2E8'


def load(folder):
    s=json.loads((folder/'share53x23.json').read_bytes())
    assert s['cut']==23 and s['tasks']==list(TASKS) and TASKS[4]=='rj45'
    data=[]
    base=None
    for m,amt,label in ROWS:
        r=s['rows'][m]
        w=r['wave']
        d=json.loads((folder/f'develop{w}.json').read_bytes())
        verify(d)
        assert d['machine']=='eight' and d['totals'][m]['sha']==r['model']
        if base is None:
            base=d['totals']['ordinary']
        assert d['totals']['ordinary']==base
        shares=[]
        for k in ('starts','steps','weighted_starts','weighted_steps'):
            v=r['counts'][k]
            value=v[4]/sum(v)
            assert abs(value-r['fractions'][k][4])<1.e-10
            shares.append(100*value)
        assert abs(shares[2]-20)<.1 and 29<shares[3]<30
        gain=(d['totals'][m]['success']-base['success'])/1024.
        if m=='ordinary':
            assert gain==0
            interval=None
        else:
            z=d['contrasts'][m]['macro']
            assert abs(z['pp']-gain)<1.e-10
            interval=z['interval']
            assert interval[0]<gain<interval[1]
        data.append((amt,label,*shares,gain,interval))
    return data


def plot(data,dest):
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
    fig=plt.figure(figsize=(12.8,7.2),facecolor='white')
    def text(x,y,s,size=11,color=INK,weight='normal',align='left'):
        fig.text(x,y,s,ha=align,va='center',fontsize=size,color=color,weight=weight)
    text(.041,.937,'任务间的风险抽样如何改变 RJ45 训练占比',19,weight='bold')
    text(.042,.879,'各组使用相同的环境步数。任务间抽样强度表示分给风险抽样的比例，剩余开局按五项等权分配。',11,SLATE)
    left=fig.add_axes([.244,.190,.339,.530])
    right=fig.add_axes([.649,.190,.257,.530])
    labels=[7.6,6.6,5.6,4.6,3.3,2.3,1.3,0.]
    text(.042,.789,'任务内抽样',11,weight='bold')
    text(.169,.789,'任务间强度',11,weight='bold',align='center')
    handles=[Line2D([],[],ls='none',marker=shape,ms=7,color=c,label=name)
             for c,shape,name in [(TEAL,'o','开局占比'),(ORANGE,'s','步数占比')]]
    fig.legend(handles=handles,ncol=2,loc='center left',bbox_to_anchor=(.276,.789),frameon=False,
               fontsize=11,labelcolor=INK,handlelength=1,columnspacing=2.)
    text(.649,.789,'五项平均成功率相对普通 PPO 的差值（百分点）',11,weight='bold')
    for ax in (left,right):
        ax.set_ylim(-.6,8.2)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.grid(axis='x',lw=.7,color=LINE,zorder=0)
        ax.tick_params(axis='x',length=0,pad=6,colors=SLATE,labelsize=10)
    left.set_xlim(16.3,42.8)
    left.set_xticks([20,25,30,35,40],[f'{i}%' for i in (20,25,30,35,40)])
    lim=[e for *_,a in data if a for e in a]
    lo=min(-.10,np.floor(min(lim)*20)/20)
    hi=max(.20,np.ceil(max(lim)*20)/20)
    right.set_xlim(lo-.01,hi+.01)
    x=np.arange(round(lo*10),round(hi*10)+1)/10
    x=x[(x>=lo-.01)&(x<=hi+.01)]
    right.set_xticks(x,['0' if not q else f'{q:+.1f}' for q in x])
    right.axvline(0,lw=1.1,color='#879EAD')
    def to_y(i):
        return .190+.530*(i+.6)/8.8
    for v in [3.95,.65]:
        fig.add_artist(Line2D([.041,.967],[to_y(v)]*2,transform=fig.transFigure,lw=.9,color=LINE))
    for y,(alpha,label,a,b,_,_,gain,ci) in zip(labels,data,strict=True):
        text(.042,to_y(y),label)
        text(.169,to_y(y),f'{alpha}%',align='center')
        left.plot([a,b],[y,y],lw=2.2,color='#BDCBD1',zorder=2)
        for v,c,m,side in [(a,TEAL,'o',-1),(b,ORANGE,'s',1)]:
            left.scatter(v,y,marker=m,color=c,s=38,zorder=3)
            left.text(v+side*.62,y,f'{v:.1f}',fontsize=10,color=c,va='center',ha='right' if side<0 else 'left')
        if ci:
            right.plot(ci,[y,y],lw=2.2,color='#688296',solid_capstyle='round',zorder=2)
            right.scatter(gain,y,color=INK,s=40,zorder=3)
        text(.966,to_y(y),'基准' if ci is None else f'{gain:+.3f}',10,INK,'bold','right')
    text(.042,.085,'按开局权重校正后，图中各组 RJ45 占开局约 20%，占步数约 29.5%。风险抽样强度为零时仍可在任务内偏向高风险初态。',10,SLATE)
    text(.042,.041,'右图横线为按初态槽配对的 95% 区间。每组只训练一次，同一五库各测 102,400 局。区间不涵盖训练和筛选带来的不确定性。',10,SLATE)
    fig.savefig(dest,dpi=145,metadata={'Software':'AlphaNIST'})
    plt.close(fig)


if __name__=='__main__':
    assert len(sys.argv)==2
    plot(load(Path(__file__).parent),sys.argv[1])
