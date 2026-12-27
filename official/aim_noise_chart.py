"""Observed crossover effects, paired intervals and original-scale attribution."""
from pathlib import Path
import json,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator
import numpy as np
from aim_noise_stats import AGES,ORDER


def draw(path,record):
    st=record['analysis']
    assert [tuple(k) for k in st['order']]==list(ORDER)
    assert st['stats']['family']==21
    pts=st['stats']['items']
    d=st['detail'][0]
    ink='#142D48'
    sub='#4A657C'
    line='#D7E0EA'
    choices=['native','network_P','network_J','noise_P','noise_J']
    labels=['总差','网络差（固定常规噪声）','网络差（固定回调噪声）','噪声差（固定常规网络）','噪声差（固定回调网络）']
    palette=[ink,'#00775D','#238C83','#944120','#C06632']
    ch='/usr/share/fonts/opentype/noto/NotoSansCJK-'
    font=lambda n,b=False:FontProperties(fname=ch+('Bold' if b else 'Regular')+'.ttc',size=n)
    fig=plt.figure(figsize=(13.3,6.95),facecolor='white')
    def text(x,y,t,size=11,b=False,c=sub,align='left'):
        fig.text(x,y,t,fontproperties=font(size,b),color=c,ha=align,va='center')
    text(.045,.931,'同样的推理噪声下，回调训练还领先多少？',20,True,ink)
    text(.046,.86,'全维建议回调组与常规不分裂组互换八维动作标准差，均值网络和观测归一化保持各自原值。正值表示换成回调组的对应部分后成功率提高。',10.8)
    text(.047,.766,'逐点拆分总差',13,True,ink)
    text(.555,.766,'四点均差及同时 95% 区间',13,True,ink)
    text(.047,.71,'两种替换顺序各占一半，单位为百分点',10)
    text(.555,.71,'横轴为百分点，右侧列出均差',10)
    left=fig.add_axes([.091,.237,.356,.386])
    right=fig.add_axes([.720,.237,.194,.386])
    for ax in (left,right):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(axis='both',labelsize=10,length=0,pad=6,colors=sub)
        ax.set_axisbelow(True)
    left.grid(axis='y',color=line,linewidth=.7)
    left.axhline(0,color=sub,lw=.9,zorder=1)
    parts={k:np.asarray(d[k]).sum(0)/1024. for k in ('native','network','noise')}
    np.testing.assert_allclose(parts['native'],parts['network']+parts['noise'],atol=1.e-12)
    for k,label,c,marker in zip(parts,['总差','网络项','噪声项'],[ink,palette[1],palette[3]],['o','s','D'],strict=True):
        y=parts[k]
        assert abs(y.mean()-pts[k]['pp'])<1.e-10
        left.plot(AGES,y,lw=2.35,marker=marker,ms=6.5,color=c,label=label,markeredgecolor='white',markeredgewidth=.9)
    left.margins(.1,.13)
    left.set_xticks(AGES)
    left.yaxis.set_major_locator(MaxNLocator(6))
    left.set_xlabel('训练轮次（千轮）',fontproperties=font(10),color=sub,labelpad=7)
    left.legend(loc='lower left',bbox_to_anchor=(-.06,1.005),ncol=3,columnspacing=1.5,frameon=False,prop=font(10))
    right.axvline(0,color=sub,lw=.9)
    right.grid(axis='x',color=line,linewidth=.7)
    right.set_ylim(-.6,4.6)
    right.set_yticks([])
    right.xaxis.set_major_locator(MaxNLocator(4))
    for j,(k,label,c) in enumerate(zip(choices,labels,palette,strict=True)):
        v=pts[k]
        lo,hi=v['joint']
        m=v['pp']
        y=4-j
        right.errorbar(m,y,xerr=[[m-lo],[hi-m]],fmt='o',ms=7,capsize=4,color=c,lw=2,markeredgewidth=1.25)
        row=.237+.386*(y+.6)/5.2
        text(.704,row,label,10,False,ink,'right')
        text(.935,row,f'{m:+.3f}',10.2,True,c)
    right.margins(x=.13)
    text(.046,.087,'五个测试库，每个组合 102,400 局。同一初态槽配对重抽 5,000 次，21 项共用临界值。只分解推理时的差异，无法撤销训练中探索变化的影响。',10)
    fig.savefig(path,dpi=155)
    plt.close(fig)


if __name__=='__main__':
    path=Path(__file__).resolve().parent/'aimNoiseFull93.json'
    draw(Path(sys.argv[1]),json.loads(path.read_bytes()))
