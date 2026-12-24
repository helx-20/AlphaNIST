"""Plot historical results separately from the fixed five-bank evaluation."""
from pathlib import Path
import json
import sys

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from fixed_five import STAMP


def plot(data,path):
    assert data['manifest']==STAMP
    def series(k,n):
        rows=data[k]
        assert all(r['trials']==n and sum(r['by_task'])==r['success'] for r in rows)
        return {p['age']//1000:100*p['success']/n for p in rows}
    old=series('single',20480)
    official=series('official',102400)
    ours=series('risk',102400)
    cool=series('cool',102400)
    hist=data['historical53']['success']/1024
    assert data['official'][0]==data['risk'][0] and tuple(cool)==(59,65,69)
    assert [v['policy'] for v in data['single'][9:]]==[v['policy'] for v in data['official']]
    assert data['historical53']['policy']==data['single'][8]['policy']
    ink='#112f45'
    grey='#627584'
    pale='#e2eaf0'
    official_c='#3456af'
    main='#00736b'
    orange='#b94a0e'
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,
                         'lines.solid_capstyle':'round','axes.linewidth':0})
    fig=plt.figure(figsize=(13.6,10.4),facecolor='white')
    def label(x,y,s,size=13,c=ink,b=False,ha='left'):
        fig.text(x,y,s,ha=ha,va='center',fontsize=size,color=c,weight='bold' if b else 'normal')
    def legend(x,y,s,c,m='o',dash=False):
        fig.add_artist(Line2D([x,x+.031],[y,y],lw=2.2,ls='--' if dash else '-',color=c,transform=fig.transFigure))
        fig.add_artist(Line2D([x+.0155],[y],color=c,marker=m,ms=7,mec='white',transform=fig.transFigure))
        label(x+.04,y,s,12.7,c,True)
    def frame(bottom,h,start,ylim,yticks,prec):
        ax=fig.add_axes([.102,bottom,.844,h])
        ax.set_xlim(start-.21,start+16.31)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.yaxis.set_major_formatter(PercentFormatter(100,prec))
        ticks=list(range(start,start+17))
        ax.set_xticks(ticks,labels=[str(t) for t in ticks])
        ax.tick_params(length=0,pad=7,colors=grey,labelsize=12.2)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=pale,lw=1)
        ax.axhline(ylim[0],color='#b3c5ce',lw=1.3)
        return ax
    def line(ax,pairs,c,m,level,z=4):
        ax.plot(list(pairs),list(pairs.values()),c=c,lw=level,marker=m,ms=8.4,mec='white',mew=1.25,zorder=z)
    def mark(ax,x,y,s,c,dx=0,dy=11,align='center',size=13.5):
        ax.annotate(s,xy=(x,y),xytext=(dx,dy),textcoords='offset points',ha=align,
                    va='bottom' if dy>=0 else 'top',color=c,fontsize=size,fontweight='bold',bbox=dict(fc="white",ec="none",alpha=.91,pad=.5),zorder=9)
    label(.049,.955,'AlphaNIST   /   五项任务的测试平均成功率',23,ink,True)
    label(.95,.952,'横轴为训练轮次（千轮）',13,grey,False,'right')
    label(.05,.878,'PPO 从 45,000 轮到 61,000 轮',16,ink,True)
    label(.95,.879,'固定单库 8741  ·  每点 20,480 局',13,grey,False,'right')
    legend(.051,.827,'手动调整开局比例（RJ45 占 40%）',grey,'s')
    legend(.513,.827,'恢复官方 PPO 的自适应抽样',official_c,'o')
    a=frame(.60,.186,45,(95.35,99.38),[96,97,98,99],0)
    a.axvline(54,ls=(0,(3,3)),lw=1.3,c='#9db0bf',zorder=1)
    line(a,{k:v for k,v in old.items() if k<=53},grey,'s',2.5)
    line(a,{53:old[53],**{k:v for k,v in old.items() if k>=54}},official_c,'o',2.5,3)
    mark(a,45,old[45],f'{old[45]:.3f}%',grey,11,1,'left')
    mark(a,53,old[53],f'{old[53]:.3f}%',grey,0,8,'center')
    mark(a,61,old[61],f'{old[61]:.3f}%',official_c,5,8,'right')
    mark(a,54,96.67,'我们的起点  ·  54,000 轮',ink,10,-1,'left',12.7)
    fig.add_artist(Line2D([.05,.95],[.533,.533],color=pale,lw=1.3,transform=fig.transFigure))
    label(.05,.496,'从同一个 54,000 轮模型出发',16,ink,True)
    label(.95,.496,'固定五库  ·  每点 102,400 局',13,grey,False,'right')
    legend(.05,.443,'官方 PPO（开熵）',official_c,'o')
    legend(.307,.443,'风险重采样（开熵，不分裂）',main,'s')
    legend(.682,.443,'末 1,000 轮关熵',orange,'D',True)
    b=frame(.132,.272,53,(98.10,99.55),[98.2,98.5,98.8,99.1,99.4],1)
    b.axvline(54,ls=(0,(3,3)),lw=1.3,c='#9db0bf',zorder=1)
    b.plot([53,54],[hist,official[54]],color=grey,lw=1.6,zorder=2)
    b.plot([53],[hist],marker='s',mfc='white',mec=grey,mew=1.6,ms=7,zorder=5)
    line(b,official,official_c,'o',2.55,4)
    line(b,ours,main,'s',2.6,5)
    for k,y in cool.items():
        b.plot([k-1,k],[ours[k-1],y],ls=(0,(3,2)),c=orange,lw=2.25,zorder=3)
        b.plot(k,y,'D',c=orange,ms=9.2,mec='white',mew=1.1,zorder=6)
        mark(b,k,y,f'{y:.3f}%',orange,4 if k==69 else 0,8,'right' if k==69 else 'center')
    b.plot(54,official[54],marker='o',mec=ink,mfc='white',mew=2.3,ms=10,zorder=7)
    mark(b,53,hist,f'{hist:.3f}%',grey,-4,7,'left',12.3)
    b.annotate(f'共同起点  {official[54]:.3f}%',xy=(54,official[54]),xytext=(54.32,99.125),
               arrowprops=dict(arrowstyle='-',color=ink,lw=1.35,shrinkB=7),
               fontsize=13.3,fontweight='bold',color=ink,zorder=8,bbox=dict(fc='white',ec='none',pad=1.5))
    mark(b,61,official[61],f'官方  {official[61]:.3f}%',official_c,15,-24)
    mark(b,68,ours[68],f'开熵  {ours[68]:.3f}%',main,18,-24,'right',13)
    label(.051,.055,'橙色虚线表示单独关熵训练 1,000 轮。下一段续训从关熵前的绿色点开始。',12.7,grey)
    fig.savefig(path,dpi=180 if len(sys.argv)==2 else int(sys.argv[2]),facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(json.loads(Path(__file__).with_name('trainingHistory72.json').read_bytes()),sys.argv[1])
