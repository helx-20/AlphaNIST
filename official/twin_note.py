"""Rebuild a held-out sibling-control report with paired uncertainty and component checks."""
import json,sys
from pathlib import Path
import numpy as np
from stream_note import digest,match
from loan_note import verify
from twin_report import bands,CODE,POLICY,MODEL,signed_record
from twin_stats import infer,TAGS,SCALES

CAPTIONS=('仅分裂 − 不分裂','首步互减 − 不分裂','三档互减 − 不分裂','首步互减 − 仅分裂',
          '三档互减 − 仅分裂','三档互减 − 首步互减')


def verify_twin(t,a,pilot):
    n=4 if pilot else 288
    assert a['count']==n and a['version']==t['code']==CODE and t['pilot'] is pilot
    assert t['policy']==a['policy']==POLICY and t['refit']==MODEL and a['arms'][0]=='half'
    s=np.array(t['sigma'])
    assert s.shape==(8,) and (s>0).all() and np.isfinite(s).all()
    x=np.asarray(t['counts'])
    m=np.asarray(t['moments'])
    g=np.asarray(t['grams'])
    assert x.shape==(n,3) and np.issubdtype(x.dtype,np.integer) and x.min()>=0
    assert m.shape==(n,5,6) and g.shape==(n,2,4,4)
    assert np.isfinite(m).all() and np.isfinite(g).all()
    assert np.array_equal(g,g.swapaxes(2,3))
    assert (m[:,:,0]>=0).all() and (m[:,:,0]%1==0).all()
    np.testing.assert_array_equal(x[:,0],np.array([r['counts'][0] for r in a['records']]).reshape(n,2).sum(1))
    np.testing.assert_array_equal(m[:,:,0].sum(1),x.sum(1))
    np.testing.assert_array_equal(m[:,0,0],x[:,0])
    assert (m[:,:,0]<=x[:,:1]*[1,3,4,8,326]).all()
    assert (x.sum(1)<=np.asarray(a['measure'])[:,5]).all()
    start=0 if pilot else 96
    np.testing.assert_array_equal(x[start:].sum(0),t['parts'])
    match(json.loads(json.dumps(bands(m[start:].sum(0)))),t['bands'])
    if pilot:
        assert t['trial'] is None and t['stats'] is None and 0<=t['max_error']<.001
        lookup={(q['index'],q['rank']):q for q in a['records']}
        found=set()
        for q in t['proofs']:
            key=q['index'],q['rank']
            r=lookup[key]
            assert q['group'] in range(3) and r['gpu']==q['gpu']
            f=(*key,q['t'],q['group'])
            assert f not in found
            found.add(f)
            clean={k:v for k,v in q.items() if k not in ('index','rank','gpu')}
            assert signed_record(clean,r)==q
        assert {r['group'] for r in t['proofs'] if not r['both_zero']}==set(range(3))
        assert max(r['full_relative'] for r in t['proofs'])==t['max_error']
    else:
        assert not t['proofs'] and t['max_error'] is None and t['trial'] is not None
        result=infer(np.asarray(a['measure']),g)
        match(result,t['stats'])


def rate(a):
    return f'{100*a:+.5f}%'


def show(z):
    q=z['stats']
    def delta(name,scale='raw'):
        a=q['scales'][scale]['details'][name]
        return f"{rate(a['value'])} [{rate(a['joint'][0])}, {rate(a['joint'][1])}]"
    print('# 两路互相评价，作用能维持多少步\n')
    conclusion='达到继续检验条件' if q['both'] else '未达到继续检验条件'
    print(f"**从首步扩到后续，{conclusion}。** 同样多的仿真步，三档互减相对只减首步的原始方差差为 {delta(TAGS[-1])}，"
          f"相对仅分裂为 {delta(TAGS[-2])}。下表各项共用同一个不分裂方差作分母，负值代表下降。\n")
    print('## 只用后两段检验\n')
    print('|比较|原始梯度，含同时区间|固定 Adam 分母，含同时区间|')
    print('|---|---:|---:|')
    for label,key in zip(CAPTIONS,TAGS,strict=True):
        print(f"|{label}|"+'|'.join(delta(key,k) for k in SCALES)+'|')
    r=q['held']
    print(f"\n第 72,000 轮模型，沿用[借道 A 组](LOAN_RESULT_CN.md)，每 8 步最多借一半刚重置的道，每卡每次上限 32。"
          f"本表只计留出的 192 个双卡批，共 {r['births']:,} 个候选新开局、{r['refs']:,} 个参照开局。"
          f"平均基准 {r['cost']:.2f} 步，副本分摊 {r['extra']:.2f} 步。"
          '不含拟合批，故仅分裂一行不必等于借道试验的全样本值。\n')
    print('## 同时存活的两路\n')
    parts=z['parts']
    print(f"共有 {parts[0]:,} 对，计入 {sum(parts):,} 个共同动作时点。出动作前判两路是否都在，包含首次终止步。"
          '先按出动作前八维均值的标准化距离分档，再从本路优势减去系数乘另一路未标准化优势。前缀使用原回报。\n')
    print('|分档|共同行数|仅首步系数|三档联合系数|')
    print('|---|---:|---:|---:|')
    b=q['fit']['beta']
    for i,k in enumerate(('首步','以后，距离平方不超过 1','以后，距离平方超过 1')):
        print(f'|{k}|{parts[i]:,}|{b[1][i]:+.6f}|{b[2][i]:+.6f}|')
    print('\n|分裂后步号|共同动作时点|两路优势相关|优势乘积均值|')
    print('|---|---:|---:|---:|')
    for k,v in zip(('1','2–4','5–8','9–16','17 及以后'),z['bands'],strict=True):
        fmt=lambda x:'未定义' if x is None else f'{x:+.7f}'
        print(f"|{k}|{v['n']:,}|{fmt(v['correlation'])}|{fmt(v['product'])}|")
    print('\n相关按所有共同动作等权，混合了任务和初态。是否改善方差用每对跨步求和后的梯度计算，保留两路、三档和受影响前缀的交叉项。\n')
    print('## 为什么会有这个差\n')
    print('固定同一批开局和同一批副本，互减的影响分为原梯度与对照的交叉项、对照自身的平方项。二者都换算到相同步数并除以不分裂基准。\n')
    print('|尺度|互减范围|交叉项|平方项|合计|')
    print('|---|---|---:|---:|---:|')
    for k,sc in enumerate(SCALES):
        for i in [1,2]:
            w=(r['cost']+r['extra'])/(r['cost']*r['variance'][k])
            cross=w*r['linear'][k][i]
            sq=w*r['quadratic'][k][i]
            np.testing.assert_allclose(cross+sq,q['scales'][sc]['details'][TAGS[i+2]]['value'],rtol=1.e-10,atol=1.e-14)
            print(f"|{('原始','固定分母')[k]}|{('首步','三档')[i-1]}|{rate(cross)}|{rate(sq)}|{rate(cross+sq)}|")
    print('\n首段 96 批拟合。留出两段各 96 批，段内配对重抽 10,000 次，两种尺度各对六项给同时 95% 区间。'
          '三档对首步和三档对仅分裂这两项均需原始区间上端小于零，固定分母下端不大于零。'
          '区间条件于冻结模型、独立开局近似和已拟合系数。没有计算同批不同开局的交叉项，没有使用反向噪声，也没有改动正在训练的策略。'
          '本次不能回答优势标准化、裁剪、Adam 多次更新后或实际成功率是否同向变化。\n')
    print('[登记与推导](TWIN_CN.md) · [逐步核验](twin_report.py) · [拟合与区间](twin_stats.py) · [留出汇总](twin76formal.json)')


def run(root,pilot_only=False):
    for mode in ('pilot','formal'):
        f=root/f'loan76{mode}.json'
        a=json.loads(f.read_bytes())
        p=root/f'twin76{mode}.json'
        t=json.loads(p.read_bytes())
        assert t['loan']==digest(f)
        verify(a)
        verify_twin(t,a,mode=='pilot')
        if mode=='pilot':
            if pilot_only:
                return
            first=digest(p),digest(f),t['sigma']
        else:
            assert first==(t['trial'],a['trial'],t['sigma'])
            show(t)


if __name__=='__main__':
    run(Path(sys.argv[1]),len(sys.argv)>2)
