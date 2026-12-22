"""Show success rates next to paired changes, separately for screening and replication."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


def entries(data,zh):
    def label(a,b):
        return b if zh else a
    names=dict(ordinary=label('Ordinary PPO','普通 PPO'),
               split=label('Safety splits','安全分裂'),
               mean=label('Averaged branches','分支回报取均值'),
               history=label('Adaptive resets','按开局历史重采样'),
               score=label('Per-step splits','逐步按分数分裂'),
               repeat=label('Long safety splits','安全分裂长训'),
               quarter=label('Risk, 25% capacity','风险分数，名额 25%'),
               mass=label('Risk / D, 50% capacity','风险分数除以 D，名额 50%'),
               thin=label('Risk / D, 25% capacity','风险分数除以 D，名额 25%'),
               rms=label('Advantage RMS','按优势均方根抽初态'),
               pulse=label('Every 4 steps','间隔 4 步'),
               sparse=label('Every 16 steps','间隔 16 步'),
               narrow=label('Top 0.5%','风险前 0.5%'),
               broad=label('Top 2%','风险前 2%'),
               mild=label('25% adaptive','按历史抽 25%'),
               strong=label('75% adaptive','按历史抽 75%'),
               recent=label('Half-life 100','半衰期 100 次'),
               long=label('Half-life 900','半衰期 900 次'),
               blendlow=label('History 25%, cap 25%','历史 25%，名额 25%'),
               blendhigh=label('History 50%, cap 25%','历史 50%，名额 25%'),
               widelow=label('History 25%, cap 50%','历史 25%，名额 50%'),
               widehigh=label('History 50%, cap 50%','历史 50%，名额 50%'),
               cellvar=label('Type and variance','分组加方差项'),
               cell=label('Start type','按起始类型分组'),
               variance=label('Variance','加方差项'),
               softcost=label('Type, fourth root cost','分组加局长四次根'),
               bandweak=label('Safety strata, 8','安全分档，8 局'),
               band=label('Safety strata, 32','安全分档，32 局'),
               bandfirm=label('Safety strata, 128','安全分档，128 局'),
               bandtotal=label('All failures, 32','总风险分档，32 局'),
               jointcost=label('Joint, square root cost','联合，局长平方根'),
               jointsoft=label('Joint, fourth root cost','联合，局长四次根'),
               jointfail=label('Joint, no cost','联合，忽略局长'),
               bytask=label('By task only','只调任务'),
               exceptplug=label('Spare RJ45','RJ45 不分裂'),
               lowplug=label('RJ45 at 1/8','RJ45 名额 1/8'),
               onlyplug=label('RJ45 only','只分裂 RJ45'),
               eighth=label('All at 1/8','全部名额 1/8'),
               hazards=label('Safety only','只看安全失败'),
               delays=label('Timeouts only','只看纯超时'),
               afterfive=label('After action 5','第 5 步后失败'),
               latehazard=label('Safety after 5','第 5 步后安全失败'),
               softtime=label('Risk with floor','近期风险保底'),
               producttime=label('Near-term risk','近期风险'),
               retainbroad=label('Corrected 2%','修正前 2%'),
               retainmean=label('Corrected 1%','修正前 1%'),
               protect=label('Total at low end','低端用总风险'),
               protectret=label('Plus correction','加回报修正'),
               strata=label('Uniform strata','均匀分层'),
               stratarisk=label('Risk strata','风险分层'))
    rows=[]
    if data.get('selection_only') and 'evaluations' in data:
        from paired_development import reference,validate
        order=data['order']
        validate(data,reference(Path(__file__).with_name('confirmVariants52.json')),order)
        assert data['trials_per_arm']==163840
        def columns(prefix):
            joint=[table['models'][prefix+j] for table in data['evaluations'] for j in '12']
            ok=sum(x['success'] for x in joint)
            unsafe=sum(sum(x['safety']) for x in joint)
            late=sum(sum(x['timeout']) for x in joint)
            assert ok+unsafe+late==163840
            return ok,[f"{ok/163840:.3%}",f"{unsafe:,}",f"{late:,}"]
        ordinary,ctrl=columns('c')
        assert ordinary==data['control']
        rows.append((names['ordinary'],ctrl,None))
        for k,p in zip(order,'ab',strict=True):
            value,cell=columns(p)
            assert value-ordinary==data['net'][k]
            rows.append((names[k],cell,data['contrasts'][k]['macro']))
        title=label('Screening with two training seeds and four tables',
                    '用两组训练种子和四个初态库筛选候选方法')
        sub=label('1,000 updates per run   /   163,840 trials per method   /   Previously opened development tables',
                  '每次续训 1,000 轮，每种方法共 163,840 局，复用第 4 组已公开的四个测试库')
        header=[label('Method','方法'),label('Success','成功率'),label('Unsafe','安全失败'),label('Timeout','超时')]
        foot=label('The highest positive difference qualifies for a fresh test. This screen cannot establish a win.',
                   '平均增益为正的首名进入独立复核。筛选结果不能单独证明方法优于普通组。')
    elif data.get('selection_only'):
        d=data['evaluation']['models']
        if 'order' in data:
            selected=tuple(data['order'])
            assert len(set(selected))==len(selected)==4
            assert set(data['training'])=={'ordinary',*selected}
            for r in data['training'].values():
                assert r['updates']==1000 and r['total']['steps']==262144000
                assert r['solver_faults']==r['entropy']==0
            best=max(selected,key=data['net'].__getitem__)
            assert data['nomination']==(best if data['net'][best]>0 else None)
        else:
            assert data['updates']==1000 and data['steps']==262144000
            single=[k for k in ('history','score') if k in data['net']]
            assert len(single)<=1
            selected=tuple(single) if single else ('split','mean')
        assert set(data['net'])==set(selected)
        for k in ('ordinary',*selected):
            a=d[k]
            assert a['success']==sum(a['by_task'])==round(a['macro']*20480)
            unsafe,late=sum(a['safety']),sum(a['timeout'])
            assert a['success']+unsafe+late==20480
            gap=None if k=='ordinary' else data['paired'][k+'_minus_ordinary']['macro']
            if gap:
                diff=a['success']-d['ordinary']['success']
                assert diff==data['net'][k] and abs(diff*100/20480-gap['pp'])<1.e-10
            rows.append((names[k],[f"{a['macro']:.3%}",str(unsafe),str(late)],gap))
        title=label('Does resampling improve success at equal step counts?',
                    '训练步数相同，重采样能提高成功率吗？')
        sub=label('Screening   /   1,000 updates per run   /   No entropy bonus   /   20,480 matched trials per model',
                  '候选筛选     每组续训 1,000 次（2.62 亿步），熵系数为零，每个模型评测同样的 20,480 局')
        header=[label('Method','方法'),label('Success','成功率'),label('Unsafe','安全失败'),label('Timeout','超时')]
        foot=label('Each row uses one training run. A positive result here requires independent replication.',
                   '每行只有一次训练。筛选集上的正收益需要用新的训练种子和初态库复核。')
    else:
        d=data['result']
        p=data['plan']
        denom=d['trials_per_model']
        assert denom==81920 and len(p['first_seeds'])==2 and len(data['evaluations'])==4
        abs_rates=[]
        for j,seed in enumerate(p['first_seeds'],1):
            rate=[d['models'][c+str(j)]['success']/denom for c in ('c','m')]
            abs_rates.append(rate)
            net=d['net_success'][j-1]
            assert net==round((rate[1]-rate[0])*denom)
            gap=d['contrasts']['pair'+str(j)]['macro']
            assert abs(gap['pp']-100*net/denom)<1.e-10
            rows.append((label(f'Seeds {seed} / {seed+1}',f'种子 {seed} / {seed+1}'),
                         [f'{v:.3%}' for v in rate]+[f'{net:+,}'],gap))
        avg=np.mean(abs_rates,axis=0)
        gap=d['contrasts']['pooled']['macro']
        assert abs(gap['pp']-100*(avg[1]-avg[0]))<1.e-10
        assert d['passed']==(min(d['net_success'])>0 and gap['interval'][0]>0)
        rows.append((label('Average','两组平均'),[f'{v:.3%}' for v in avg]+[f"{np.mean(d['net_success']):+,.1f}"],gap))
        title=label('Independent replication of the selected sampler','重采样方法的独立复核')
        sub=label(f"{names[p['method']]}   /   {p['updates']:,} updates per run   /   Four new initial-state tables   /   81,920 trials per model",
                  f"{names[p['method']]}     每组续训 {p['updates']:,} 次，用 4 个新初态库，每个模型评测 81,920 局")
        header=[label('Seeds','训练种子'),label('Ordinary','普通组'),label('Method','方法组'),label('Net wins','净增局数')]
        foot=label('A pass requires both pairs to improve and the lower endpoint for the average to exceed zero.',
                   '通过条件为两组都提高成功率，且两组平均增幅的区间下限大于零。')
    return title,sub,header,rows,foot


def draw(data,dest,zh=False,*,preview=False):
    title,sub,header,rows,foot=entries(data,zh)
    label=lambda a,b:b if zh else a
    ink='#172d39'
    slate='#46616e'
    faint='#d7e2e6'
    accent='#106969'
    warn='#ae541e'
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP' if zh else 'DejaVu Sans',
                         'text.color':ink,'font.size':11,'axes.unicode_minus':False})
    fig=plt.figure(figsize=(13,6.9 if len(rows)>3 else 5.45),facecolor='white')
    def put(x,y,s,**kw):
        fig.text(x,y,s,va='center',**kw)
    put(.035,.910,title,fontsize=21,weight='bold')
    put(.035,.822,sub,color=slate,fontsize=11)
    count=len(rows)
    high,low=.677,.263
    h=(high-low)/count
    x=[.036,.293,.390,.476]
    for i,(v,xx) in enumerate(zip(header,x)):
        put(xx,.725,v,ha='right' if i else 'left',color=slate,weight='bold',fontsize=10.7)
    put(.524,.725,label('Change vs ordinary PPO (percentage points)','相对普通组的变化（百分点）'),
        weight='bold',color=slate,fontsize=10.7)
    limits=[r[2]['interval']+[r[2]['pp']] for r in rows if r[2]]
    lo,hi=min(0.,float(np.min(limits))),max(0.,float(np.max(limits)))
    span=max(.1,hi-lo)
    ax=fig.add_axes([.523,low,.322,high-low])
    ax.set_xlim(lo-span*.11,hi+span*.11)
    ax.set_ylim(0,count)
    ax.set_yticks([])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]))
    ax.tick_params(axis='x',length=0,pad=4,labelsize=10,colors=slate)
    ax.spines[:].set_visible(False)
    ax.set_facecolor('none')
    ax.grid(axis='x',color=faint,lw=.75,zorder=0)
    ax.axvline(0,color=ink,lw=1.25,zorder=2)
    for j in range(count+1):
        fig.add_artist(mpl.lines.Line2D([.035,.963],[high-h*j]*2,transform=fig.transFigure,color=faint,lw=.85))
    for j,(name,cols,gap) in enumerate(rows):
        y=high-h*(j+.5)
        bold=not data.get('selection_only') and j==count-1
        for i,(xx,txt) in enumerate(zip(x,[name,*cols])):
            put(xx,y,txt,fontsize=12,weight='bold' if bold or i in (0,1) else 'normal',
                ha='right' if i else 'left')
        k=count-j-.5
        if gap is None:
            ax.plot([0],[k],'s',color=slate,ms=6)
            put(.96,y,label('Reference','基准'),ha='right',color=slate,fontsize=10.5)
            continue
        left,right=gap['interval']
        pp=gap['pp']
        color=accent if pp>0 else warn if pp<0 else slate
        ax.hlines(k,left,right,lw=2,color=color,zorder=3)
        ax.vlines([left,right],k-.072,k+.072,color=color,lw=1.6,zorder=3)
        ax.scatter([pp],[k],s=82 if bold else 66,c=color,edgecolor='white',linewidth=1.25,zorder=4)
        put(.96,y,f'{pp:+.3f}',ha='right',color=color,fontsize=13,weight='bold')
    put(.035,.127,foot,color=slate,fontsize=10.5)
    put(.035,.068,label('Bars show paired 95% intervals over starting slots. They exclude variation across training runs.',
                        '误差线为按初态槽配对重抽的 95% 区间，不包含重新训练带来的波动。'),color=slate,fontsize=10.5)
    if preview:
        put(.96,.92,'TEST DATA',ha='right',fontsize=11,color=warn)
    fig.savefig(dest,dpi=150,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result',type=Path)
    parser.add_argument('image',type=Path)
    parser.add_argument('--zh',action='store_true')
    a=parser.parse_args()
    draw(json.loads(a.result.read_text()),a.image,a.zh)
