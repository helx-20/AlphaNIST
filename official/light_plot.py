"""Two-panel plot for the matched long comparison. Draw only fully paired points."""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter, MaxNLocator


def draw(d,dest,zh=False):
    pairs=d['compared']
    n=len(pairs)
    assert 1<=n<=10 and d['n_trials']==20480
    label=lambda en,cn:cn if zh else en
    models=d['models']
    points=np.arange(n+1)
    spec=[('tree',label('Safety splits','安全分裂'),'#006e66','o'),
          ('control',label('Ordinary','普通续训'),'#c05717','s')]
    series={}
    for key,_,_,_ in spec:
        values=[models['start']]
        for i in points[1:]:
            v=models[key+str(i)]
            assert v['steps']==262144000*i and v['updates']==1000*i
            values.append(v)
        for v in values:
            assert v['success']==round(v['macro']*20480)
        series[key]=np.asarray([v['macro'] for v in values])*100
    change=np.array([p['macro']['pp'] for p in pairs])
    interval=np.array([p['macro']['interval'] for p in pairs])
    np.testing.assert_allclose(change,(series['tree']-series['control'])[1:],atol=1e-10)
    ink='#182b37'
    slate='#425963'
    faint='#d8e2e4'
    accent='#215d9c'
    mpl.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':slate,
                         'xtick.color':slate,'ytick.color':slate,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
                         'font.family':'Noto Sans CJK JP' if zh else 'DejaVu Sans',
                         'axes.unicode_minus':False})
    fig,(a,b)=plt.subplots(1,2,figsize=(13,6.25),gridspec_kw=dict(width_ratios=[1.24,1]))
    fig.subplots_adjust(left=.073,right=.975,top=.716,bottom=.25,wspace=.21)
    fig.text(.042,.91,label('Does safety splitting help with longer training?','延长训练后，安全分裂能提高成功率吗？'),
             fontsize=21,weight='bold')
    fig.text(.042,.844,label('Same starting policy at update 53,000   •   20,480 matched trials per checkpoint   •   1,000 updates = 262,144,000 actions per run',
                                '两组从第 53,000 次更新的同一策略出发    每个检查点测相同的 20,480 局    每 1,000 次更新各用 2.62 亿步'),
             fontsize=11,color=slate)
    for ax,title in [(a,label('Five-task success (%)','五任务平均成功率（%）')),
                     (b,label('Split advantage (percentage points)','分裂组减普通组（百分点）'))]:
        ax.set_title(title,loc='left',fontsize=13,fontweight='bold',pad=12)
        ax.xaxis.set_major_locator(FixedLocator(points))
        ax.set_xlim(-.15,n+.18)
        ax.tick_params(axis='both',length=0,pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=faint,lw=.75)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6,min_n_ticks=3))
        ax.set_xlabel(label('Further updates (thousands)','从起点起继续训练的更新次数（千次）'),labelpad=10)
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    lo,hi=np.min(list(series.values())),np.max(list(series.values()))
    pad=max(.08,(hi-lo)*.13)
    a.set_ylim(lo-pad,min(hi+pad,100.01))
    a.axhline(series['tree'][0],lw=1.15,color='#8a9aa1',ls=(0,(4,3)))
    for key,desc,color,marker in spec:
        a.plot(points,series[key],color=color,marker=marker,label=desc,lw=2.2,ms=7,
               markeredgecolor='white',markeredgewidth=1.2,zorder=3)
    a.scatter([0],[series['tree'][0]],s=78,c=ink,edgecolor='white',linewidth=1.2,zorder=4)
    fig.legend(*a.get_legend_handles_labels(),loc='upper right',ncol=2,frameon=False,
               bbox_to_anchor=(.982,.973),fontsize=11,handlelength=1.8,columnspacing=1.4)
    b.axhline(0,color=ink,lw=1.15)
    b.plot(points,np.r_[0.,change],lw=1.3,color=accent,alpha=.6)
    b.scatter([0],[0.],color=ink,s=45,zorder=4)
    b.vlines(points[1:],interval[:,0],interval[:,1],color=accent,lw=1.7)
    for limit in interval.T:
        b.hlines(limit,points[1:]-.065,points[1:]+.065,color=accent,lw=1.7)
    b.scatter(points[1:],change,color=accent,s=65,edgecolor='white',lw=1.25,zorder=4)
    b.margins(y=.14)
    fig.text(.042,.072,label('Bars show 95% paired intervals over starting slots. Each arm has one training run. Intervals exclude variation across training runs.',
                              '误差线是按初态槽配对重抽得到的 95% 区间。每组只有一条训练轨迹，区间不包含重新训练带来的波动。'),
             fontsize=10,color=slate)
    fig.savefig(dest,dpi=150,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('curve',type=Path)
    p.add_argument('image',type=Path)
    p.add_argument('--zh',action='store_true')
    args=p.parse_args()
    draw(json.loads(args.curve.read_text()),args.image,args.zh)
