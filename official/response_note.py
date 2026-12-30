"""Summarize two prespecified, fixed-input response comparisons."""
from pathlib import Path
import json,sys
import numpy as np
from response_stats import analyze

HERE=Path(__file__).resolve().parent
NAMES={'safety':'旧策略安全失败前五步','control':'相同时刻、任务和局龄的其他道'}


def pct(v):
    return f"{100*v['point']:+.2f}% [{100*v['lo']:+.2f}, {100*v['hi']:+.2f}]"


def render(d,name):
    n=115 if name=='law' else 116
    assert d['family']==(24 if n==115 else 48) and d['n']==96 and d['draws']==10000
    assert d['match']['tasks']==[358,85,141,126,137]
    topic='换开局表' if n==115 else '按优势挑片段'
    plan='原表 P、首帧表 X、逐槽表 S' if n==115 else '按时间整段抽 P、随机抽 R、按优势大小加权 W、加权并约束两项优势统计 C'
    s=['# '+topic+'以后，同一观测上的动作还会少波动吗','',
       '沿用'+plan+'。每个独立双卡批有两次打乱得到的参数增量，按两者均值更新一次起点参数。使用原库 84 千轮的观测归一化，计算七关节截断后的平均动作，第八维原样。各维相对起点的变化除以起点的原标准差。只保留在旧策略安全失败前五步有同期对照的 847 对观测，五项任务分别 358、85、141、126、137 对。其他道也可能失败。','',
       '**记录中只保存了两次更新的平均增量。** 这里只能看到平均参数产生的动作，不能恢复一次完整训练的动作方差。结果不包含观测统计更新，也没有让策略重新执行动作。','',
       '下表都用右组动作变化的方差迹作分母。误差等于左组方差加上两组均值差平方，误差变化等于方差变化加偏移项。末列为两组均值差与右组均值的内积除以右组方差，负数表示平均动作变化在原方向上减弱。区间为 96 批联合留一、10,000 次高斯乘子得到的 '+str(d['family'])+' 项 95% 同时区间，临界值 '+format(d['crit'],'.5f')+'。固定输入不重抽，平方项用异批内积估计，允许为负。','']
    for k,label in NAMES.items():
        s+=['## '+label,'','| 左对右 | 方差变化 | 偏移项 | 误差变化 | 原方向增减 |','|---|---:|---:|---:|---:|']
        for pair in d['pairs']:
            v=[d['items'][k+'_'+pair+'_'+a] for a in ['var','bias','mse','along']]
            assert abs(v[0]['point']+v[1]['point']-v[2]['point'])<1.e-12
            s.append('| '+' 对 '.join(pair)+' | '+' | '.join(map(pct,v))+' |')
        s+=['','各对照的平均动作变化平方与自身方差之比为'+'、'.join(f" {p[1]} {d['levels'][k][p]['strength']*100:.2f}%" for p in d['pairs'] if p==next(q for q in d['pairs'] if p[1]==q[1]))+'。','']
    s+=['旧观测上的动作变化无法给出新策略的成功率。详见[事先方案](UPDATE_RESPONSE_CN.md)、[观测和动作复算](response_gram.py)、[区间计算](response_stats.py)及[逐项结果]('+name+'Response'+str(n)+'.json)。']
    return '\n'.join(s)


def run(name):
    n=115 if name=='law' else 116
    data=json.loads((HERE/f'{name}Response{n}.json').read_bytes())
    result=analyze(HERE,name)
    for k in data:
        if k not in ('items','levels','crit'):
            assert result[k]==data[k]
    np.testing.assert_allclose(result['crit'],data['crit'],atol=1.e-11)
    for k in result['items']:
        for a,v in result['items'][k].items():
            np.testing.assert_allclose(v,data['items'][k][a],atol=1.e-11)
    for k in NAMES:
        for p in data['pairs']:
            for a,v in result['levels'][k][p].items():
                np.testing.assert_allclose(v,data['levels'][k][p][a],atol=1.e-11)
    return render(data,name)


if __name__=='__main__':
    assert Path(sys.argv[1]).resolve()==HERE and sys.argv[2] in ('law','pick')
    print(run(sys.argv[2]))
