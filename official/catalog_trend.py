"""Plot the full screening cohort without using intermediate scores for ranking."""
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, PercentFormatter
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np
from catalog_progress import AGES, ORDER, CONTROL, NAMES, table, timeline, signed


def draw(values,delta,dest,preview=False):
    assert tuple(values)==(*ORDER,CONTROL) and delta.shape==(7,5)
    for k in values:
        assert values[k].shape==(6,) and values[k][0]==100823
        assert (values[k]>=0).all() and (values[k]<=102400).all()
    np.testing.assert_array_equal(delta,np.stack([values[k][1:]-values[CONTROL][1:] for k in ORDER]))
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
    ink='#122e44'
    quiet='#496175'
    grid='#dae3e9'
    paper='#ffffff'
    green='#00776a'
    blue='#2568ab'
    orange='#be571e'
    violet='#80429b'
    fig=plt.figure(figsize=(14,10.8),facecolor=paper)
    def label(x,y,s,size=11,shade=ink,heavy=False,anchor='left'):
        return fig.text(x,y,s,ha=anchor,va='center',fontsize=size,color=shade,
                        weight='bold' if heavy else 'normal')
    title='从同一官方起点续训，五次评测与均匀 PPO 对照'
    label(.045,.951,('绘图测试 · ' if preview else '')+title,21,ink,True)
    label(.046,.902,'每个点对应五任务等权的 102,400 局。虚线为同库均匀组，浅色区域为最后关熵的 1,000 轮。',12,quiet)
    spec=[('只重采初态',('poolplain','flowplain','histplain')),
          ('重采初态并在途中分裂',('pooltree','flowtree','histtree','histlight'))]
    low,high=np.array(list(values.values())).min()/1024,np.array(list(values.values())).max()/1024
    margin=max(.025,(high-low)*.09)
    x=np.arange(54,60)
    for j,(title,keys) in enumerate(spec):
        x0=.097+j*.469
        label(x0,.842,title,14,ink,True)
        a=fig.add_axes([x0,.564,.383,.214],facecolor='none')
        a.axvspan(58,59.10,facecolor='#f0f5f9')
        for name,color,mark in zip(keys,(blue,orange,green,violet),('o','s','^','D')):
            a.plot(x,values[name]/1024,lw=1.9,color=color,marker=mark,ms=5.2,clip_on=False)
        a.plot(x,values[CONTROL]/1024,lw=1.9,color=ink,marker='o',ms=5.2,
               mfc='white',linestyle=(0,(3,2)),zorder=5)
        a.set_ylim(low-margin,high+margin)
        a.set_xlim(53.9,59.1)
        a.set_xticks(x,labels=[f'{k},000' for k in x])
        a.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=2))
        a.yaxis.set_major_locator(MaxNLocator(5,steps=[1,2,2.5,5,10]))
        a.set_axisbelow(True)
        a.grid(axis='y',color=grid,linewidth=.7)
        a.tick_params(labelsize=10,colors=quiet,length=0,pad=5)
        for b in a.spines.values():
            b.set_visible(False)
        captions=['固定风险','更新风险','逐槽历史'] if j==0 else ['固定＋2%','更新＋2%','历史＋2%','历史＋0.5%']
        for i,(caption,color,mark) in enumerate(zip(captions,(blue,orange,green,violet),('o','s','^','D'))):
            x1=x0+i*(.114 if j==0 else .096)
            fig.add_artist(Line2D([x1,x1+.015],[.806]*2,lw=1.9,color=color,transform=fig.transFigure))
            fig.add_artist(Line2D([x1+.0075],[.806],color=color,marker=mark,ms=5,transform=fig.transFigure))
            label(x1+.02,.806,caption,9.8,quiet)
    label(.046,.477,'同轮次相对均匀 PPO 的净增成功局数',15,ink,True)
    label(.95,.477,'＋  多成功',11,green,True,'right')
    label(.83,.477,'−  少成功',11,'#a5431f',True,'right')
    x0,x1=.292,.95
    dx=(x1-x0)/5
    y0=.392
    dy=.043
    for i,k in enumerate(AGES):
        label(x0+(i+.5)*dx,y0+dy,f'{k},000',11,quiet,True,'center')
    scale=max(float(np.abs(delta).max()),1.)
    palette=LinearSegmentedColormap.from_list('net',['#923b1f','#f5e0d3','#f4f7f8','#cbe7df','#006658'],N=501)
    for j,key in enumerate(ORDER):
        y=y0-j*dy
        label(.046,y,NAMES[key],11,ink,j in (0,2,4))
        for i,v in enumerate(delta[j]):
            # Asinh retains sign and resolves small differences beside an outlier.
            value=np.arcsinh(v/65.)/np.arcsinh(scale/65.)
            fill=palette((1.+value)/2)
            fig.add_artist(Rectangle((x0+i*dx,y-.5*dy),dx,dy,transform=fig.transFigure,
                                     facecolor=fill,edgecolor=paper,linewidth=1.9))
            luma=np.array(fill[:3])@np.array([.2126,.7152,.0722])
            label(x0+(i+.5)*dx,y,signed(v),11,ink if luma>.585 else paper,True,'center')
    label(.046,.073,'每 1,024 局对应 1 个百分点。颜色深浅表示差值大小，区间和训练种子的复核另列。',10.5,quiet)
    label(.046,.044,'五张表重复用于开发。单策略只按第 59,000 轮选择，中间成绩和推理时的路由均不参与选择。',10.5,quiet)
    fig.savefig(dest,dpi=138,facecolor=paper)
    plt.close(fig)


if __name__=='__main__':
    assert len(sys.argv)==2
    rows,_=timeline(Path(__file__).parent)
    draw(*table(rows),Path(sys.argv[1]))
