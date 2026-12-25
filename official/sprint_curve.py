"""Render the eight jointly audited post-restart evaluations. No smoothing or imputation."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator,FuncFormatter
from matplotlib.lines import Line2D
from sprint_note import load as audited,ARMS,label,CORE

INK='#142d42'
MUTED='#445b6e'
BLUE='#1f65af'
WARM='#bd470e'
GREY='#788ba1'
RULE='#dce5eb'


def data(root):
    cfg,rows,d,_=audited(root,80,'full')
    assert list(rows)==list(range(73,81)) and d['stats']['family']==47
    x=np.array(list(rows))
    values=np.array([[100*rows[a]['totals'][label(m,a)]['macro'] for a in rows] for m in ARMS])
    assert tuple(ARMS)==('plain','price','sprint') and values.shape==(3,8)
    def point(k):
        t=d['stats']['items'][CORE+'_'+str(k)]
        assert t['simultaneous'] is not None
        return [t['pp'],*t['simultaneous']]
    effects=np.array([point(i) for i in (*x,'mean')])
    np.testing.assert_allclose(effects[:-1,0],values[2]-values[0],atol=1.e-10)
    np.testing.assert_allclose(effects[-1,0],effects[:-1,0].mean(),atol=1.e-10)
    assert cfg['limit']==40 and cfg['age']==8
    return x,values,effects


def make(x,y,e):
    assert np.array_equal(x,np.arange(73,81)) and y.shape==(3,8) and e.shape==(9,3)
    assert (y<=100).all() and (y>=0).all() and (e[:,1]<=e[:,0]).all() and (e[:,0]<=e[:,2]).all()
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.unicode_minus':False,
                         'text.color':INK,'xtick.color':MUTED,'ytick.color':MUTED,'axes.labelcolor':MUTED})
    fig=plt.figure(figsize=(13.6,6.6),facecolor='white')
    fig.text(.057,.918,'同一开局重采样方法下，分裂后成功率怎样变化',fontsize=19,weight='bold')
    fig.text(.057,.859,'第 72,000 轮同一起点  ·  五项任务等权  ·  每点 102,400 局  ·  采用各自训练出的动作噪声',color=MUTED,fontsize=11)
    ax=fig.add_axes([.086,.225,.475,.495])
    bx=fig.add_axes([.665,.225,.254,.495])
    fig.text(.058,.774,'五任务平均成功率',size=13,weight='bold')
    fig.text(.627,.774,'新版减不分裂',size=13,weight='bold')
    for a in (ax,bx):
        a.tick_params(length=0,pad=8)
        a.spines[:].set_visible(False)
        a.set_axisbelow(True)
    ax.grid(axis='y',color=RULE,linewidth=.8)
    ax.set_xticks(x)
    ax.set_xlabel('训练轮次（千轮）',labelpad=8)
    step=max(.05,np.ceil(np.ptp(y)*100/6)/100)
    if step>.05:
        step=np.ceil(step*10)/10
    ax.set_ylim(np.floor(y.min()/step-.22)*step,np.ceil(y.max()/step+.2)*step)
    ax.set_xlim(72.78,80.22)
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda r,_:f'{r:.2f}%'))
    ax.axvline(76.5,color='#8596a5',linestyle=(0,(2,3)),lw=1.)
    ax.text(76.5,.955,'重启',ha='center',va='top',color=MUTED,transform=ax.get_xaxis_transform(),
            bbox=dict(boxstyle='round,pad=.12',fc='white',ec='none'),fontsize=9)
    lines=[]
    for i,c,n,mk in ((1,GREY,'旧版分裂','^'),(0,BLUE,'不分裂','o'),(2,WARM,'新版分裂','s')):
        line,=ax.plot(x,y[i],color=c,lw=1.8 if i==1 else 2.25,marker=mk,markersize=6.7 if i else 7.4,
                      ls='--' if i==1 else '-',markeredgecolor='white',markeredgewidth=.9,label=n)
        lines.append(line)
    ax.legend(handles=[lines[i] for i in (1,0,2)],frameon=False,ncol=3,loc='center right',
              bbox_to_anchor=(1.03,1.135),fontsize=10,columnspacing=1.1,handletextpad=.5)
    low,high=min(e[:,1].min(),0),max(e[:,2].max(),0)
    step=.1 if high-low<.8 else .2
    bx.set_xlim(np.floor(low/step)*step-.01,np.ceil(high/step)*step+.01)
    bx.set_ylim(8.6,-.6)
    bx.axvspan(bx.get_xlim()[0],bx.get_xlim()[1],0,1.06/9.2,color='#ebf2f8',lw=0)
    bx.grid(axis='x',color=RULE,linewidth=.8)
    bx.axvline(0.,lw=1.1,color=INK)
    bx.xaxis.set_major_locator(MultipleLocator(step))
    bx.xaxis.set_major_formatter(FuncFormatter(lambda r,_:'0' if abs(r)<1.e-9 else f'{r:+.1f}'))
    bx.set_xlabel('成功率差（百分点）',labelpad=8)
    bx.set_yticks(range(9),[str(k) for k in x]+['平均'])
    for j,(score,l,h) in enumerate(e):
        col=INK if j==8 else WARM
        bx.errorbar(score,j,xerr=[[score-l],[h-score]],fmt='D' if j==8 else 'o',color=col,
                    ms=6.5,capsize=3,lw=1.6,markeredgewidth=1.2)
        bx.text(1.03,j,f'{score:+.3f}',color=col,transform=bx.get_yaxis_transform(),ha='left',va='center',
                fontsize=10,weight='bold' if j==8 else 'normal')
    fig.text(.958,.775,'横线为同时 95% 区间',size=10,ha='right',color=MUTED)
    fig.add_artist(Line2D([.057,.96],[.107,.107],lw=1,transform=fig.transFigure,color=RULE))
    fig.text(.057,.052,'同一批初态配对重抽 5,000 次。区间同时覆盖主表的 47 项比较。每组各训一次，区间只反映测试初态带来的波动。',size=10,color=MUTED)
    return fig


if __name__=='__main__':
    f=make(*data(Path(sys.argv[1])))
    f.savefig(sys.argv[2],dpi=165,facecolor='white',metadata={'Software':'AlphaNIST'})
    plt.close(f)
