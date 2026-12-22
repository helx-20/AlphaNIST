"""Draw paired changes in the number of distinct safety failures covered."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

KEYS = ('safety','mixture','product','adjusted_safety','adjusted_mixture','adjusted_product')
WINDOW = 'within_eight'
BLUE = '#123153'
INK = '#192D45'
MUTED = '#51677E'
GREEN = '#006A61'
RED = '#AB402E'


def data(root):
    cols = []
    for it in (53000,54000):
        path = root/f'timingFlow{it}.json'
        raw = json.loads(path.read_text())
        fixed = json.loads((root/f'timingFixed{it}.json').read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == fixed['source']
        assert fixed['iteration'] == raw['settings']['iteration'] == it
        assert fixed['lock'] == hashlib.sha256((root/'timingCalibration53.json').read_bytes()).hexdigest()
        for div in ('4','2'):
            z = fixed['comparison'][div]
            d = z['covered']
            n = d['safety']['total']
            v = d['rules']
            assert set(v) == set(KEYS)
            ref = v['safety']['safety'][WINDOW]['total']
            points = []
            for k in KEYS:
                y = v[k]['safety']
                hit = y[WINDOW]['total']
                early = y['two_to_eight']['total']
                term = y['terminal']['total']
                assert 0 <= max(early,term) <= hit <= min(n,early+term)
                gain = loss = 0
                if k != 'safety':
                    p = d['paired'][k][WINDOW]
                    gain,loss,shared = [p[a]['total'] for a in ('gained','lost','shared')]
                    assert shared+gain == hit and shared+loss == ref
                assert v[k]['in_cohort']+v[k]['outside_cohort'] == z['copies']
                points.append((hit,early,gain,loss))
            cols.append((it,div,n,d['first_action']['total'],z['copies'],points))
    return cols


def render(cols, dst, zh=False):
    tr = lambda a,b:b if zh else a
    mpl.rcParams.update({'font.family':tr('DejaVu Sans','Noto Sans CJK JP'),'font.size':11})
    fig = plt.figure(figsize=(14,8.8),facecolor='white')
    def txt(x,y,s,size=11,color=INK,bold=False,align='left'):
        fig.text(x,y,s,color=color,fontsize=size,weight='bold' if bold else 'normal',
                 ha=align,va='center')
    def fill(x,y,w,h,c):
        fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,color=c,lw=0,zorder=0))
    txt(.04,.953,tr('Which safety failures get a copy within eight actions?',
                      '安全失败前八步，哪些回合能分到副本？'),21,BLUE,True)
    txt(.04,.902,tr('Frozen policies on unbranched paths. Each task has the same copy count at every step across all six rules.',
                     '冻结两版策略，回放未分裂轨迹。同一任务、同一步，六种分配规则发出的副本数完全相同。'),12,MUTED)
    names = [('Safety alone','只用安全分'),('Safety × soft timing','安全分 × 平滑时间项'),
             ('Safety × timing','安全分 × 时间项'),('Calibrated safety','只用校准安全分'),
             ('Calibrated × soft timing','两项校准后平滑混合'),('Calibrated × timing','两项校准后相乘')]
    left,right = .275,.968
    step = (right-left)/4
    for i in range(2):
        x = left+2*i*step
        it,_,n,first,_,_ = cols[2*i]
        assert cols[2*i+1][2:4] == (n,first)
        fill(x,.790,2*step-.005,.077,BLUE)
        txt(x+step,.842,tr(f'Policy {it:,}',f'策略 {it:,}'),13,'white',True,'center')
        txt(x+step,.809,tr(f'{n} safety failures, {first} on action one',
                             f'{n} 局安全失败，其中 {first} 局首步失败'),10,'#DBEAF8',False,'center')
    txt(.04,.752,tr('Ranking score','分配依据'),13,BLUE,True)
    txt(.04,.719,tr('Distinct episodes','按回合去重'),10,MUTED)
    for j,(it,div,n,first,copies,values) in enumerate(cols):
        x = left+step*j
        ctr = x+.5*step-.0025
        txt(ctr,.752,tr(f'Limit {100//int(div)}%',f'名额上限 {100//int(div)}%'),12,BLUE,True,'center')
        txt(ctr,.719,tr(f'{copies:,} copies',f'共 {copies:,} 份副本'),10,MUTED,False,'center')
        for i,(hits,early,gain,loss) in enumerate(values):
            yc = .661-i*.087
            net = gain-loss
            shade = '#EFF3F8' if not net else ('#E1F3EF' if net>0 else '#FBEDE8')
            dark = INK if not net else (GREEN if net>0 else RED)
            fill(x,yc-.040,step-.005,.081,shade)
            if j == 0:
                txt(.04,yc,tr(*names[i]),12,INK,i==0)
            label = f'{hits:,}' if not i else f'{hits:,}  ({net:+d})'
            txt(ctr,yc+.014,label,14,dark,True,'center')
            txt(ctr,yc-.017,tr(f'Lead 2–8  ·  {early}',f'提前 2–8 步覆盖 {early} 局'),9.5,MUTED,False,'center')
    fill(.04,.159,.92,.002,'#D5E0EA')
    txt(.04,.131,tr('Parentheses show the change from safety alone. A hit at lead 1 is the pre-action state of the terminal step.',
                     '括号内为相对第一行的净增局数。提前 1 步指触发失败的动作执行前，提前 2–8 步的统计允许同一局也命中最后一步。'),10.8,MUTED)
    txt(.04,.093,tr('The smaller count includes every episode hit at lead 2–8, even if also hit at lead 1. The cap applies to fresh lanes per task.',
                     '名额按每个任务当步刚重置的环境数计算。时间项估计在本局最终安全失败的条件下，八步内出错的概率。'),10.8,MUTED)
    txt(.04,.055,tr('Soft timing uses 1/8 + 7h/8. Coverage on recorded paths cannot establish a change in policy success.',
                     '平滑时间项为 1/8 + 7h/8。轨迹回放只衡量分配覆盖，无法说明训练后成功率的变化。'),10.8,MUTED)
    fig.savefig(dst,dpi=155,facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--zh',action='store_true')
    args = p.parse_args()
    render(data(args.root),args.output,args.zh)
