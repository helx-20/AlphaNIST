"""Render a common-bank comparison from the nine-policy audit."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch


def render(report, out):
    plt.rcParams.update({"font.family":"Noto Sans CJK JP","axes.unicode_minus":True})
    ink='#132e45'
    faint='#50687a'
    accent='#075e61'
    orange='#995322'
    fig=plt.figure(figsize=(12.7,5.9),facecolor='white')
    def label(x,y,t,size=11,color=ink,**kw):
        fig.text(x,y,t,fontsize=size,color=color,va='center',**kw)
    label(.044,.935,'同时筛选开局和分裂轨迹，能额外提高成功率吗？',19,weight='bold')
    label(.045,.854,'同一训练种子对   /   从 53,000 续训 1,000 次   /   每种设置评测 20,480 局   /   五项任务等权',11,faint)
    label(.045,.75,'成功率和相对普通 PPO 多成功的局数',13,weight='bold')
    label(.56,.75,'叠加收益减去两项各自收益',13,weight='bold')
    label(.046,.655,'历史抽样',10,faint)
    for j in range(3):
        label(.182+j*.126,.655,('不分裂','最多 25%','最多 50%')[j],10,faint,ha='center')
    for i,row in enumerate(report['grid']):
        y=.542-i*.151
        label(.07,y,('0%','25%','50%')[i],12,ha='center')
        for j,k in enumerate(row):
            x=.182+j*.126
            r=report['arms'][k]
            highlight=k=='blendhigh'
            bg='#e8f4f1' if i*j else '#eff3f6'
            if highlight:
                bg=accent
            fig.add_artist(FancyBboxPatch((x-.056,y-.06),.112,.12,
                           boxstyle='round,pad=.006,rounding_size=.01',
                           transform=fig.transFigure,lw=0,facecolor=bg))
            label(x,y+.021,f"{100*r['success']/report['trials']:.3f}%",13,
                  'white' if highlight else ink,weight='bold',ha='center')
            label(x,y-.029,'普通 PPO' if k=='ordinary' else f"{r['net']:+d} 局",10,
                  '#daf6f2' if highlight else faint,ha='center')
    label(.562,.655,'历史抽样 × 分裂上限',10,faint)
    label(.95,.655,'百分点',10,faint,ha='right')
    ax=fig.add_axes([.708,.207,.247,.405])
    ax.set_xlim(-.50,.20)
    ax.set_ylim(4.5,-.5)
    ax.axvline(0,color='#87a1ad',lw=1,ls='--')
    for i,k in enumerate(['blendlow','widelow','blendhigh','widehigh','mean']):
        r=report['difference'][k]
        est=r['macro']['pp']
        lo,hi=r['macro']['interval']
        c=orange if i==4 else ink
        ax.plot([lo,hi],[i,i],lw=2,color=c,solid_capstyle='round')
        ax.scatter([est],[i],marker='D' if i==4 else 'o',color=c,s=45,zorder=3)
        name=['25%  ×  25%','25%  ×  50%','50%  ×  25%','50%  ×  50%','四种平均'][i]
        ax.text(-.41,i,name,va='center',ha='right',fontsize=10,color=c,transform=ax.get_yaxis_transform())
        ax.text(-.06,i,f"{est:+.3f}".replace('-','−'),va='center',ha='right',fontsize=10,
                color=c,transform=ax.get_yaxis_transform())
    ax.set_xticks([-.45,-.30,-.15,0,.15],['−0.45','−0.30','−0.15','0','+0.15'])
    ax.tick_params(colors=faint,length=0,labelsize=10)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    label(.045,.100,'分裂上限按该任务当步新开的环境数计算。右图的负值表示两种方法叠加后，增益小于两者单独使用时的增益之和。',10,faint)
    label(.045,.048,'横线为同一开发库按初态槽配对重抽的 95% 区间。九种设置各训练一次，区间未计入训练波动。',10,faint)
    fig.savefig(out,dpi=138)
    plt.close(fig)


if __name__=='__main__':
    render(json.loads(Path(sys.argv[1]).read_text()),sys.argv[2])
