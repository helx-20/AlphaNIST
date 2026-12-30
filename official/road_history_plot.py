"""Per-checkpoint and four-checkpoint series, paired early-to-latest difference."""
import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm

FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-'
def font(n,bold=False):
    return fm.FontProperties(fname=FONT+('Bold' if bold else 'Regular')+'.ttc',size=n)

INK='#142d45'
SUB='#465e75'
GRID='#dce6ef'
COL={'D':'#697884','DR':'#006a64','F':'#ab5715','A':'#5a48af','CR':'#1766a2'}
NAME={'D':'从头开局','DR':'提前八步','F':'提前四步','A':'动态时点','CR':'超力加权重开'}


def render(d,out):
    ages=np.array(d['ages'])
    keys=[k for k in ('A','DR','F','CR','D') if k in d['methods']]
    assert len(ages)%4==0 and ages[0]==85
    n=len(keys)
    v=np.asarray(d['counts'])[0].sum(0)
    factor=d['trials']/100.
    plt.rcParams.update({'font.family':'DejaVu Sans','xtick.color':SUB,'ytick.color':SUB,
                         'axes.spines.top':False,'axes.spines.left':False,
                         'axes.spines.right':False,'axes.spines.bottom':False,
                         'text.color':INK,'axes.unicode_minus':False})
    fig=plt.figure(figsize=(12,2.6+n*1.25),facecolor='white')
    def note(x,y,s,n=12,b=False,c=INK,**kw):
        fig.text(x,y,s,fontproperties=font(n,b),color=c,**kw)
    note(.025,.94,f'{ages[0]}–{ages[-1]} 千轮的成功率走势',19,True)
    note(.025,.895,'五库原噪声，每点 102,400 局，所有组使用同一批评测初态。',11,False,SUB)
    note(.16,.833,'浅线为每千轮结果，粗线为四点平均',12,True)
    note(.65,.833,'末四点比首四点每次多成功多少局',12,True)
    ylo=np.floor(10*(v.min()/factor-.015))/10
    yhi=np.ceil(10*(v.max()/factor+.015))/10
    low=min(q['joint'][0]*factor for k,q in d['items'].items() if k.endswith('_gain'))
    high=max(q['joint'][1]*factor for k,q in d['items'].items() if k.endswith('_gain'))
    xlo=min(-50,np.floor(low/50)*50)
    xhi=max(50,np.ceil(high/50)*50)
    bands=fig.add_axes([.65,.135,.235,.67])
    bands.set(xlim=(xlo,xhi),ylim=(-.5,n-.5),yticks=[],xticks=np.arange(np.ceil(xlo/100)*100,xhi+1,100))
    bands.grid(axis='x',color=GRID,lw=.8)
    bands.axvline(0,color=SUB,lw=1)
    bands.tick_params(length=0,pad=6,labelsize=9)
    for j,k in enumerate(keys):
        i=d['methods'].index(k)
        vals=v[:,i]/factor
        color=COL[k]
        bottom=.135+(.67/n)*(n-1-j)
        h=.67/n
        note(.025,bottom+.54*h,NAME[k],12,True,color,va='center')
        note(.025,bottom+.28*h,k,10,False,SUB,va='center')
        a=fig.add_axes([.16,bottom+.04*h,.445,h*.88])
        a.set(xlim=(ages[0]-.53,ages[-1]+.53),ylim=(ylo,yhi),yticks=[ylo,yhi],
              xticks=ages.reshape(-1,4).mean(1))
        a.set_yticklabels([f'{t:.1f}%' for t in (ylo,yhi)],fontsize=8)
        a.tick_params(length=0,pad=6)
        a.grid(axis='y',color=GRID,lw=.8)
        for s in ages[:-1:4]:
            if s>ages[0]:
                a.axvline(s-.5,color=GRID,lw=.8)
        a.plot(ages,vals,color=color,alpha=.4,marker='o',ms=4,lw=1.3)
        for g,u in zip(ages.reshape(-1,4),vals.reshape(-1,4),strict=True):
            a.plot([g[0]-.32,g[-1]+.32],[u.mean()]*2,color=color,lw=3,solid_capstyle='round')
        a.set_xticklabels([f'{g[0]}–{g[-1]}' for g in ages.reshape(-1,4)] if j==n-1 else [],fontsize=9)
        item=d['items'][k+'_gain']
        mu=item['pp']*factor
        lo,hi=np.array(item['joint'])*factor
        z=n-1-j
        bands.plot([lo,hi],[z,z],lw=2,color=color,solid_capstyle='round')
        bands.plot(mu,z,'o',color=color,ms=8)
        note(.975,bottom+.49*h,f'{mu:+.2f}',12,True,color,ha='right',va='center')
    note(.025,.042,f'横线是 {d["family"]} 项同时 95% 区间。按初态配对重抽，保留每个初态的重复试次。区间没有计入训练种子差异。',10,False,SUB)
    fig.savefig(out,dpi=145)
    plt.close(fig)


if __name__=='__main__':
    d=json.loads(Path('roadHistory117'+sys.argv[1]+'.json').read_bytes())
    render(d,sys.argv[2])
