"""Two distinct denominators for successful episodes, then simultaneous held-out changes."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FuncFormatter
from failure_joint_note import load, LABEL, fixed
from failure_design_note import read, NAME
from failure_design import ARMS, AXES

INK='#16334b'
SUB='#415c72'
GRID='#dbe4eb'
GROUP=('#275d9b','#00796b','#87521e')


def inspect(root):
    observed=load(root)
    val,fit=read(root)
    for a in ('ten','slot'):
        n='failure'+a+'81formal.json'
        assert observed['files'][n]==val['files'][n]
    return observed,val


def top_data(obs):
    result=[]
    for law in ('ten','slot'):
        moments=obs['tables'][law]['moments']
        stats=moments['classes']
        s=stats['success']
        hit=sum(stats[k]['count'] for k in ('safety','timeout'))
        for i,key in enumerate(('centered','scaled')):
            f=sum(stats[k]['energy'][i]*stats[k]['count'] for k in ('safety','timeout'))/hit
            ratio=(s['energy'][i]/f)**.5
            z=obs['estimates']['success']['rows'][law+':'+key]
            np.testing.assert_allclose([s['count']/(s['count']+hit),ratio,s['part'][i+2]],
                                       [s['share'],moments['rms_ratio'][i],z['value']],rtol=1.e-10)
            result.append((law,i,s['share'],ratio,z))
    return result


def design_data(val):
    out=[]
    for s in ARMS[1:]:
        base=val['arms']['ten']
        now=val['arms'][s]
        for k,key in enumerate(AXES):
            z=val['intervals']['rows'][s+':'+key]
            np.testing.assert_allclose(z['value'],now['objectives'][k]/base['objectives'][k]-1.,atol=1.e-11)
            if k==0:
                np.testing.assert_allclose(1+z['value'],base['ess_per_10k']/now['ess_per_10k'],atol=1.e-11)
            out.append((s,k,z))
    return out


def dot(ax,x,y,row,color,marker='o'):
    a,b=row['joint']
    assert a<x<b
    ax.plot([100*a,100*b],[y,y],lw=2.8,c=color,solid_capstyle='round')
    ax.plot(100*x,y,marker,color=color,ms=8.6,mec='white',mew=1.0)


def axes(f,box):
    ax=f.add_axes(box)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.set_yticks([])
    ax.tick_params(length=0,pad=5,colors=SUB,labelsize=10)
    ax.grid(axis='x',color=GRID,lw=.8)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}%'.replace('-','−')))
    return ax


def make(obs,val):
    top=top_data(obs)
    rows=design_data(val)
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.unicode_minus':False,
                         'text.color':INK,'axes.labelcolor':SUB,'axes.titlecolor':INK})
    f=plt.figure(figsize=(13,9.4),facecolor='white')
    left=.055
    f.text(left,.942,'成功局贡献多少梯度波动，优化失败权重能改变什么？',size=19,weight='bold')
    f.text(left,.905,'固定第 72,000 轮策略  /  十档与逐槽各 96 个双卡批  /  五项任务等权',size=11,color=SUB)
    f.text(left,.844,'01    成功局的单局梯度与累计贡献',size=14,weight='bold')
    lab=['开局表','梯度尺度','成功局比例','单局大小 / 失败局','成功局占全部梯度波动的比例']
    for x,t in zip([left,.145,.296,.422,.582],lab):
        f.text(x,.798,t,color=SUB,size=10.6)
    ax=axes(f,[.582,.582,.272,.197])
    ax.set_ylim(-.5,3.5)
    ax.set_xlim(min(0.,100*min(z[-1]['joint'][0] for z in top)),max(100.,100*max(z[-1]['joint'][1] for z in top)))
    ax.xaxis.set_major_locator(MaxNLocator(5))
    for j,(law,i,prop,ratio,z) in enumerate(top):
        h=.582+.197*(3.5-j)/4
        name=['原始','固定 Adam 分母'][i]
        if not i:
            f.text(left,h,LABEL[law],va='center',weight='bold')
            f.text(.296,h,fixed(prop,2),va='center')
        f.text(.145,h,name,va='center')
        f.text(.422,h,fixed(ratio,1),va='center')
        dot(ax,z['value'],3-j,z,GROUP[i],['o','s'][i])
        f.text(.876,h,fixed(z['value'],1),va='center',color=GROUP[i],weight='bold')
    f.text(left,.519,'单局大小取未加权梯度的均方根。右侧累计贡献计入各类局数和开局权重平方，按步中心化。',size=10.5,color=SUB)
    f.text(left,.457,'02    换开局表后，等步数下三个指标的相对变化',size=14,weight='bold')
    f.text(left,.419,'独立留出样本换算，均以十档表为基准。负数表示改善。',size=10.5,color=SUB)
    span=[t for _,_,r in rows for t in r['joint']]
    a,b=100*min(0,min(span)),100*max(0,max(span))
    pad=max((b-a)*.09,.015)
    names=['失败权重二阶矩 × 成本','原始梯度波动','固定 Adam 分母下的波动']
    for i in range(3):
        x=.194+i*.266
        ax=axes(f,[x,.203,.17,.147])
        ax.set_ylim(-.5,2.5)
        ax.set_xlim(a-pad,b+pad)
        ax.xaxis.set_major_locator(MaxNLocator(3,min_n_ticks=2))
        ax.axvline(0,color=SUB,lw=1.,ls='--')
        f.text(x,.373,names[i],size=10.5,color=SUB)
        for j,(s,k,z) in enumerate(rows[i::3]):
            assert k==i
            h=.203+.147*(2.5-j)/3.
            if not i:
                f.text(left,h,NAME[s],va='center',weight='bold')
            dot(ax,z['value'],2-j,z,GROUP[i],['D','o','s'][i])
            tag=(f"{100*z['value']:+.2f}%" if abs(z['value'])>=.00005 else '约 0%').replace('-','−')
            f.text(x+.182,h,tag,color=GROUP[i],size=10.5,va='center',weight='bold')
    f.text(left,.127,'每局平均步数计作成本。失败权重指标越低，每万步有效失败数越高。下图仅换开局概率，不分裂。',size=10.4,color=SUB)
    f.text(left,.08,'线段为同组 95% 同时区间，上图按 8 项、下图按 9 项分别计算。只反映采样波动，不含重训差异。',size=10.4,color=SUB)
    f.text(left,.043,'策略项用标准化前的优势计算，尚未经过 PPO 裁剪与多次参数更新。图中数值不能直接换算为成功率。',size=10.4,color=SUB)
    return f


if __name__=='__main__':
    fig=make(*inspect(Path(sys.argv[1])))
    fig.savefig(sys.argv[2],dpi=165,facecolor='white',metadata={'Software':'AlphaNIST'})
