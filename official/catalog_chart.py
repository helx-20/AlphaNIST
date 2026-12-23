"""Plot the seven locked screening contrasts and their five-task decomposition."""
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from catalog_rank_note import read
from fixed_five import TASKS
from global_diversity import NAMES,TITLES
from replica_choice import freeze,CONTROL,ORDER


def table(report,ranking,choice):
    assert report['tasks']==list(TASKS) and report['reference']==CONTROL
    assert report['closed_endpoint'] and report['at']==59000 and report['bootstrap']==5000
    assert ranking['order']==sorted(ORDER,key=lambda m:-choice['scores'][m])
    assert ranking['selected']==choice['selected']==ranking['order'][0]
    values={}
    for m in (CONTROL,*ORDER,'adaptive'):
        k=m+'59'
        row=report['totals'][k]
        win=np.array(row['by_task'])
        assert win.shape==(5,) and win.dtype.kind=='i'
        assert np.array_equal(win,choice['models'][m]['by_task'])
        assert np.all(win>=0) and np.all(win+row['safety']+row['timeout']==20480)
        assert row['success']==choice['scores'][m]==win.sum()==report['counts'][m]['clean']
        values[m]=win
    rows=[]
    for m in ranking['order']:
        x=ranking['methods'][m]
        v=report['pairs'][m+'_minus_'+CONTROL]['outcomes']['clean']
        task=values[m]-values[CONTROL]
        assert x['net']==v['net']==sum(v['by_bank'])==task.sum()
        assert v['by_task']==task.tolist()
        assert abs(v['macro']['pp']-x['pp'])<1.e-10 and abs(x['pp']-task.sum()/1024)<1.e-10
        band=np.array(x['simultaneous'])
        assert band.shape==(2,) and band[0]<=x['pp']<=band[1]
        assert np.allclose(band,x['pp']+ranking['baseline_radius']*np.array([-1,1]),rtol=0,atol=1.e-10)
        rows.append((m,int(values[m].sum()),task,x['pp'],*band))
    return rows


def signed(n):
    return '0' if n==0 else f'{n:+d}'.replace('-','−')


def plot(rows,control,dest):
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
    dark='#162f46'
    muted='#4c6273'
    grid='#d7e1e7'
    pos='#006b64'
    neg='#ae4621'
    fig=plt.figure(figsize=(14.5,7.9),facecolor='white')
    # Coordinates are proportions of the canvas. Each row has exactly one shared baseline.
    def text(x,y,s,size=11,color=dark,bold=False,anchor='left'):
        return fig.text(x,y,s,fontsize=size,ha=anchor,va='center',color=color,
                        weight='bold' if bold else 'normal')
    def box(x,y,w,h,color):
        fig.add_artist(Rectangle((x,y),w,h,facecolor=color,edgecolor='none',
                                 transform=fig.transFigure,zorder=-2))
    text(.039,.943,'七种全库重采样方法与均匀 PPO 的比较',21,bold=True)
    text(.04,.883,f'第 59,000 轮单策略   /   每种 102,400 局   /   均匀 PPO 成功率 {control/1024:.3f}%'
         '   /   官方起点 98.460%   /   官方持续开熵 98.471%',12,muted)
    box(.04,.834,.92,.0015,grid)
    x0,x1=.329,.592
    ylim=.226
    height=.5
    dy=height/7
    axis=fig.add_axes([x0,ylim,x1-x0,height],facecolor='none')
    extent=max(max(abs(a),abs(b)) for *_,a,b in rows)
    target=max(extent,.005)/2
    power=10.**np.floor(np.log10(target))
    tick=next(i*power for i in (1,1.5,2,2.5,3,4,5,6,8,10,12) if i*power>=target)
    axis.set(xlim=(-2.15*tick,2.15*tick),ylim=(-.5,6.5),yticks=[])
    ticks=tick*np.arange(-2,3)
    axis.set_xticks(ticks,['0' if t==0 else f'{t:+.4f}'.rstrip('0').rstrip('.').replace('-','−') for t in ticks])
    axis.tick_params(axis='x',length=0,pad=6,labelsize=10,colors=muted)
    for s in axis.spines.values():
        s.set_visible(False)
    for t in ticks:
        axis.axvline(t,color=muted if not t else grid,lw=1.4 if not t else .75,zorder=0)
    text(.04,.772,'抽样方法',12,bold=True)
    text(.237,.772,'成功率',11,bold=True,anchor='right')
    text(.308,.772,'净增局数',11,bold=True,anchor='right')
    text((x0+x1)/2,.772,'成功率差及七项同时 95% 区间（百分点）',11,bold=True,anchor='center')
    cell=.068
    start=.620
    mids=start+(np.arange(5)+.5)*cell
    text(start+.17,.798,'各任务相对均匀 PPO 多成功的局数',11,bold=True,anchor='center')
    for x,name in zip(mids,TITLES,strict=True):
        text(x,.754,name,10,muted,anchor='center')
    maxval=max(1,max(max(abs(row[2])) for row in rows))
    for j,(m,score,by_task,pp,lo,hi) in enumerate(rows):
        y=ylim+height-dy*(j+.5)
        if j%2==0:
            box(.034,y-dy/2,.570,dy,'#f3f7f9')
        text(.04,y,NAMES[m],11.5,bold=j==0)
        text(.237,y,f'{score/1024:.3f}%',11,bold=j==0,anchor='right')
        net=score-control
        c=pos if net>0 else neg if net<0 else muted
        text(.308,y,signed(net),12,c,True,'right')
        axis.plot([lo,hi],[6-j]*2,c=c,lw=2,marker='|',ms=8,solid_capstyle='butt')
        axis.plot(pp,6-j,'o',ms=8,mfc=c,mec='white',mew=1)
        for x,n in zip(mids,by_task,strict=True):
            c=pos if n>0 else neg if n<0 else muted
            strength=(abs(n)/maxval)**.65
            fill=1-(1-np.array(mpl.colors.to_rgb(c)))*(.045+strength*.84)
            box(x-cell/2+.001,y-dy/2+.002,cell-.002,dy-.004,fill)
            text(x,y,signed(n),11.8,'white' if strength>.72 else dark,True,'center')
    box(.04,.153,.92,.0015,grid)
    text(.04,.112,'右侧每列各有 20,480 局，五列相加为总净增。绿色表示增加，橙色表示减少。'
         '横线按同一批初态槽配对重抽 5,000 次得到。',11,muted)
    text(.04,.062,'筛选只用一组训练种子。区间覆盖七个与均匀 PPO 的比较，未计入重新训练的波动。'
         '各候选之间的 21 个差值另行计算。',11,muted)
    fig.savefig(dest,dpi=155,facecolor='white')
    plt.close(fig)


def main(folder,dest):
    d,choice=read(folder)
    report=json.loads((folder/'catalog59.json').read_bytes())
    assert freeze(report)==choice
    plot(table(report,d,choice),choice['scores'][CONTROL],dest)


if __name__=='__main__':
    assert len(sys.argv)==2
    main(Path(__file__).resolve().parent,Path(sys.argv[1]))
