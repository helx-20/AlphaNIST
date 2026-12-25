"""Show the two eight-point trajectories and the original eleven simultaneous intervals."""
import sys,json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter,MaxNLocator
from fixed_note import read,confirm
from fixed_panel import AGES,TAGS,label

INK='#122e45'
MUTED='#465e73'
TICK='#536b7e'
RULE='#dbe4ea'
BLUE='#1f65af'
RUST='#bc470f'


def table(x):
    assert tuple(x['ages'])==AGES and tuple(TAGS)==('fixedplain','fixedfork')
    y=np.array([[x['totals'][label(m,a)]['success'] for a in AGES] for m in TAGS])
    assert y.shape==(2,8) and y.dtype.kind in 'ui' and 0<=y.min()<=y.max()<=102400
    y=y.astype(np.int64)
    delta=y[1]-y[0]
    assert np.array_equal(delta,[x['pairs'][str(a)]['clean']['net'] for a in AGES])
    stats=x['stats']
    confirm(stats,delta)
    assert x['settings']['selected'] in ('slot','ten')
    mode='逐槽' if x['settings']['selected']=='slot' else '十档'
    r=stats['rows']
    extra=[delta.mean(),(delta@(np.arange(8)-3.5))/42.,delta[4:].mean()-delta[:4].mean()]
    keys=list(map(str,AGES))+['mean','slope','shift']
    out=[]
    for name,p in zip(keys,np.r_[delta,extra]/1024.,strict=True):
        q=r[name]
        np.testing.assert_allclose(q['pp'],p,atol=1.e-12,rtol=0.)
        ci=q['joint']
        assert ci is None or ci[0]<=p<=ci[1]
        out.append((p,*ci) if ci is not None else (p,np.nan,np.nan))
    return mode,y/1024.,np.asarray(out)


def load(root):
    read(root,80,True)
    return table(json.loads((root/'fixedFull80.json').read_bytes()))


def val(z,n=3):
    q=f'{z:+.{n}f}'.replace('-','−')
    return f'{0:.{n}f}' if abs(z)<.5*10**(-n) else q


def graph(mode,y,d):
    assert y.shape==(2,8) and d.shape==(11,3) and np.isfinite(y).all()
    assert np.allclose(y[1]-y[0],d[:8,0],rtol=0,atol=1.e-11)
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.unicode_minus':False,
                         'text.color':INK,'xtick.color':TICK,'ytick.color':TICK,'axes.labelcolor':MUTED})
    fig=plt.figure(figsize=(13.6,7.8),facecolor='white')
    fig.text(.055,.921,f'固定{mode}开局抽样表后，分裂对成功率的影响',size=19,weight='bold')
    fig.text(.055,.872,'共同起点为第 72,000 轮   /   五任务等权，每点 102,400 局   /   各模型保留训练所得动作噪声',
             color=MUTED,size=11)
    a=fig.add_axes([.092,.355,.451,.39])
    b=fig.add_axes([.656,.355,.265,.39])
    for ax in (a,b):
        ax.tick_params(length=0,pad=7)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
    fig.text(.055,.798,'五任务平均成功率',size=13,weight='bold')
    fig.text(.604,.798,'分裂减不分裂',size=13,weight='bold')
    fig.text(.961,.798,'横线为同时 95% 区间',size=10,ha='right',color=MUTED)
    x=np.array(AGES)
    a.grid(axis='y',lw=.85,color=RULE)
    a.set_xlim(72.77,80.23)
    a.set_xticks(x)
    a.set_xlabel('训练轮次（千轮）',labelpad=7)
    pad=max(.025,.12*np.ptp(y))
    a.set_ylim(max(0.,y.min()-pad),min(100.,y.max()+pad))
    a.yaxis.set_major_locator(MaxNLocator(nbins=6,steps=[1,2,2.5,5,10]))
    a.yaxis.set_major_formatter(FuncFormatter(lambda z,_:f'{z:.2f}%'))
    a.axvline(76.5,lw=1.15,color='#8aa0b2',ls=(0,(2.,3.)))
    a.text(76.5,1.03,'重启',color=MUTED,size=9,ha='center',va='bottom',transform=a.get_xaxis_transform())
    for v,c,m,n in zip(y,[BLUE,RUST],['o','s'],['不分裂','分裂'],strict=True):
        a.plot(x,v,marker=m,markersize=7.2 if m=='o' else 6.5,color=c,lw=2.2,
               markeredgecolor='white',markeredgewidth=1,ls='-' if m=='o' else (0,(4,1.7)),label=n)
    a.legend(loc='center right',bbox_to_anchor=(1.028,1.149),ncol=2,frameon=False,fontsize=10.5,
             handletextpad=.54,columnspacing=1.35)
    low=min(0.,np.nanmin(d[:8]))
    high=max(0.,np.nanmax(d[:8]))
    margin=max(.03,(high-low)*.10)
    b.set_xlim(low-margin,high+margin)
    b.set_ylim(7.65,-.65)
    b.set_yticks(range(8),list(map(str,AGES)))
    b.xaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]))
    b.xaxis.set_major_formatter(FuncFormatter(lambda z,_:'0' if abs(z)<1.e-12 else val(z,2)))
    b.set_xlabel('成功率差（百分点）',labelpad=7)
    b.grid(axis='x',color=RULE,lw=.85)
    b.axvline(0.,lw=1.15,color=INK)
    for j,(p,l,h) in enumerate(d[:8]):
        if np.isfinite([l,h]).all():
            b.errorbar(p,j,xerr=[[p-l],[h-p]],color=RUST,fmt='o',ms=5.7,lw=1.6,capsize=3.,markeredgewidth=1.2)
        else:
            b.plot(p,j,marker='o',markersize=6.,mfc='white',mec=RUST)
        b.text(1.024,j,val(p),ha='left',va='center',transform=b.get_yaxis_transform(),color=RUST,size=10)
    fig.add_artist(Line2D([.055,.957],[.239,.239],lw=1.,transform=fig.transFigure,color=RULE))
    for i,(title,row) in enumerate(zip(['八点平均差','每千轮斜率差','后四点均差减前四点均差'],
                                              d[8:],strict=True)):
        left=[.055,.355,.665][i]
        p,l,h=row
        ci=f'[{val(l,4)}, {val(h,4)}]' if np.isfinite(l+h) else '无有效区间'
        fig.text(left,.182,title,weight='bold',size=11.2)
        fig.text(left,.129,val(p,4),weight='bold',size=15.5,color=INK)
        fig.text(left+.092,.13,ci,size=10.4,color=MUTED)
        if i:
            fig.add_artist(Line2D([left-.024]*2,[.119,.207],lw=1.,transform=fig.transFigure,color=RULE))
    fig.text(.055,.053,'差值用百分点表示，斜率按每千轮计。37,530 个初态槽配对重抽 5,000 次，区间同时覆盖 11 项。每组只训一次，区间不含训练波动。',size=10,color=MUTED)
    return fig


if __name__=='__main__':
    root=Path(sys.argv[1])
    fig=graph(*load(root))
    fig.savefig(sys.argv[2],dpi=165,facecolor='white',metadata={'Software':'AlphaNIST'})
    plt.close(fig)
