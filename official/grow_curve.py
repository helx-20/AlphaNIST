"""Read frozen report files. The original cooldowns branch off the two 58k parents."""
from pathlib import Path
import sys
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, MaxNLocator, FuncFormatter
import numpy as np
from grow_progress import timeline,unfold,ARMS,LABEL


def draw(counts,split,early,dest,preview=False):
    x=np.asarray(list(counts))
    end=int(x[-1])
    assert 59<=end<=65 and np.array_equal(x,np.arange(54,end+1))
    assert tuple(split)==tuple(x[1:])
    primary={m:np.array([counts[i][m]['clean'] for i in x])/1024 for m in ARMS}
    old={m:early[m]['clean']/1024 for m in ARMS}
    diff=np.array([split[i]['macro']['pp'] for i in x[1:]])
    iv=np.array([split[i]['macro']['interval'] for i in x[1:]])
    np.testing.assert_allclose(diff,(primary['tree']-primary['plain'])[1:],atol=1.e-10,rtol=0)
    assert np.isfinite(iv).all() and np.all(iv[:,1]>=iv[:,0])
    assert primary['tree'][0]==primary['plain'][0]==100823/1024
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
    paper='#ffffff'
    ink='#132f42'
    tone='#4a6075'
    line='#dbe4ea'
    palette={'plain':'#04756a','tree':'#ac4c16'}
    marker={'plain':'o','tree':'s'}
    fig=plt.figure(figsize=(13.1,9.1),facecolor=paper)
    def label(x,y,s,z=11,color=ink,heavy=False,align='left'):
        return fig.text(x,y,s,ha=align,va='center',fontsize=z,color=color,weight='bold' if heavy else 'normal')
    header=('绘图测试 · ' if preview else '')+'从 58,000 轮继续训练，延后关熵'
    label(.055,.948,header,22,heavy=True)
    subtitle='固定五库 · 每个点 102,400 局 · 五任务等权 · 每 2,000 轮更新一次风险模型'
    label(.056,.895,subtitle,12,tone)
    label(.947,.949,f'测至第 {end},000 轮',12,tone,True,'right')
    for i,s in enumerate(ARMS):
        x0=.056+i*.147
        fig.add_artist(Line2D([x0,x0+.034],[.837]*2,lw=2.2,color=palette[s],transform=fig.transFigure))
        fig.add_artist(Line2D([x0+.017],[.837],color=palette[s],marker=marker[s],ms=6.4,transform=fig.transFigure))
        label(x0+.043,.837,LABEL[s],11.5,palette[s],True)
    fig.add_artist(Line2D([.355,.399],[.837]*2,lw=1.7,ls=(0,(3,2)),color=tone,transform=fig.transFigure))
    fig.add_artist(Line2D([.399],[.837],marker='D',markeredgecolor=tone,markeredgewidth=1.4,ms=7,
                          markerfacecolor='white',transform=fig.transFigure))
    label(.413,.837,'原训练在 59,000 轮关熵收尾',11,tone)
    label(.945,.837,'竖虚线为延长组重启时刻',10.5,tone,False,'right')
    a=fig.add_axes([.111,.478,.83,.318])
    b=fig.add_axes([.111,.158,.83,.184])
    for ax in (a,b):
        ax.set_xlim(53.75,end+.44)
        if end==65:
            ax.axvspan(64,65.33,color='#eaf3f7',lw=0,zorder=0)
        ax.axvline(58,color='#758d9d',ls=(0,(2,3)),lw=1,zorder=1)
        ax.set_xticks(x,labels=[f'{int(k)},000' for k in x])
        ax.tick_params(axis='both',which='both',length=0,colors=tone,labelsize=10,pad=6)
        ax.grid(axis='y',color=line,lw=.75)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_visible(False)
    vals=[*old.values(),*(v for s in ARMS for v in primary[s])]
    lo,hi=min(vals),max(vals)
    span=max(.35,hi-lo)
    a.set_ylim(lo-.10*span,hi+.14*span)
    a.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=1))
    a.yaxis.set_major_locator(MaxNLocator(6,steps=[1,2,2.5,5,10]))
    for s in ARMS:
        c=palette[s]
        a.plot([58,59],[primary[s][4],old[s]],lw=1.7,ls=(0,(3,2)),color=c,zorder=2)
        a.plot([59],[old[s]],ls='none',marker='D',mfc=paper,mec=c,mew=1.8,ms=8.8,zorder=5)
        a.plot(x,primary[s],marker=marker[s],lw=2.1,color=c,mec=paper,mew=.9,ms=7,zorder=4)
    a.plot([54],[primary['tree'][0]],marker='o',ms=6,mec=paper,mfc=ink,zorder=6)
    label(.056,.394,'同一轮次，加分裂减不分裂',14,ink,True)
    label(.947,.394,'百分点  ·  竖线表示各次比较的配对 95% 区间',10.6,tone,False,'right')
    b.axhline(0,lw=1.05,color=tone,zorder=2)
    extent=max(.05,np.abs(iv).max())*1.20
    b.set_ylim(-extent,extent)
    b.yaxis.set_major_locator(MaxNLocator(5,steps=[1,2,2.5,5,10]))
    b.yaxis.set_major_formatter(FuncFormatter(lambda v,_:'0' if abs(v)<1.e-8 else f'{v:+.2f}'.replace('-','−')))
    b.plot(x[1:],diff,color='#a1b1bd',lw=1.2,zorder=3)
    for t,v,(l,r) in zip(x[1:],diff,iv,strict=True):
        c='#365c81' if l<=0<=r else ink
        b.plot([t,t],[l,r],lw=1.5,color=c,zorder=4)
        b.plot([t,t],[l,r],ls='none',marker='_',ms=7,mew=1.5,color=c,zorder=5)
        b.plot([t],[v],ls='none',marker='o',ms=6.5,mfc=c,mec=paper,mew=.9,zorder=6)
    note='蓝色底纹为延长组最后关熵的 1,000 轮。' if end==65 else '延长组仍在开熵阶段。'
    label(.055,.078,note+'下图只纳入实线对应的两组策略，虚线终点另列。',10.5,tone)
    label(.055,.044,'每组只训练一次。配对区间反映固定模型在同一批初态上的评测差异，未涵盖换训练种子的波动。',10.5,tone)
    fig.savefig(dest,dpi=140,facecolor=paper)
    plt.close(fig)


if __name__=='__main__':
    assert len(sys.argv)==3
    draw(*unfold(*timeline(Path(__file__).parent,int(sys.argv[1]))),Path(sys.argv[2]))
