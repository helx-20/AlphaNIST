"""Archived schedules on the same observations and same historical validation table."""
from pathlib import Path
import sys,json
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt


def plot(data,dest):
    assert data['n']==9600 and data['trials']==20480
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
    ink='#152C3F'
    gray='#495F71'
    series=[('off_restart','#BD4A24','o','关熵，54,000 轮后重启'),
            ('on_continuous','#006C79','s','开熵 0.006，连续训练')]
    fig,grid=plt.subplots(2,2,figsize=(11.5,7.25))
    fig.subplots_adjust(left=.079,right=.928,bottom=.118,top=.758,wspace=.32,hspace=.62)
    def title(x,y,text,size,color=ink,weight='normal'):
        fig.text(x,y,text,va='center',size=size,color=color,weight=weight)
    title(.039,.937,'百步内完成数一升一降，两组安全失败都增加',19,weight='bold')
    title(.04,.877,'上排来自同一张 20,480 局测试表，下排使用同一批 9,600 条历史观测。两次训练还在重启和种子上有差别。',10.8,gray)
    fields=[('百步内干净成功（局）',lambda a:a['by100'],[16400,18000],[16500,17000,17500,18000],',d'),
            ('安全失败（局）',lambda a:a['safety'],[140,320],[150,200,250,300],',d'),
            ('第七关节动作标准差',lambda a:a['std'][6],[0,.32],[0,.1,.2,.3],'.3f'),
            ('第七关节采样动作预计超限（%）',lambda a:a['current_actor_current_std']*100,[0,12],[0,4,8,12],'.2f')]
    for ax,(name,fn,ylim,yt,fmt) in zip(grid.flat,fields,strict=True):
        ax.set_title(name,loc='left',pad=10,size=12,color=ink,weight='bold')
        ax.set_xlim(53.85,59.1)
        ax.set_ylim(*ylim)
        ax.set_xticks(range(54,60),[str(j)+'k' for j in range(54,60)])
        ax.set_yticks(yt)
        ax.tick_params(axis='both',colors=gray,length=0,pad=5,labelsize=10)
        ax.grid(axis='y',color='#D9E3E8',linewidth=.8)
        ax.spines[:].set_visible(False)
        for k,color,mark,label in series:
            records=data['arms'][k]
            years=[v['at']//1000 for v in records]
            assert years==list(range(54,60)) and all(v['success']+v['safety']+v['timeout']==20480 for v in records)
            v=list(map(fn,records))
            ax.plot(years,v,color=color,marker=mark,lw=2,ms=5.4,label=label)
            ax.text(59.16,v[-1],format(v[-1],fmt),va='center',color=color,weight='bold',size=10.5)
    fig.legend(*grid.flat[0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.958,.845),
               ncol=2,frameon=False,labelcolor=ink,fontsize=10)
    title(.04,.043,'横轴为训练轮次。超限概率按高斯分布和 0.9 倍评测限幅计算，仅描述这批固定输入，不能直接推断超时原因。',10,gray)
    fig.savefig(dest,dpi=135,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(json.loads(Path(__file__).with_name('entropyHistory60.json').read_bytes()),Path(sys.argv[1]))
