from copy import deepcopy
from pathlib import Path

from paired_jobs import coordinates, fingerprint, validate_host, reference, validate, BANKS
from test_paired_development import example, reject


def test():
    base=reference(Path(__file__).with_name('confirmVariants52.json'))
    data=example(base)
    order=data['order']
    code='a'*40
    cfg=coordinates(13,order,code)
    assert [r['training_gpu'] for r in cfg['jobs'].values()]==[0,2,4,6]
    host=data['host']=dict(code=code,plan=fingerprint(cfg),training={},tests=[{} for _ in BANKS])
    for i,(k,v) in enumerate(cfg['jobs'].items()):
        host['training'][k]=dict(gpu=2*i,stage=f'{i:064x}')
        assert v['control']==base['training']['c'+k[1]]['stem']
        for j,group in enumerate(host['tests']):
            g=base['host']['tests'][j]['c'+k[1]]['gpu']
            assert g==2*j+i%2 and v['evaluation_gpus'][j]==g
            group[k]=dict(gpu=g,log=f'{8+4*i+j:064x}',summary='f'*64)
    validate(data,base,order)
    validate_host(data,cfg)
    from paired_groups import candidate,GROUPS
    old=GROUPS.get(13)
    try:
        GROUPS[13]=(order,code)
        pick=candidate(data,base,13)
        assert pick['first_seeds']==[118,120] and pick['evaluation_seeds']==[2463000,2463100,2463200,2463300]
        assert pick['method']==order[0] and pick['net']==27
        assert pick['baseline']==cfg['baseline'] and pick['development']==cfg
        GROUPS[13]=(order[::-1],code)
        reject(lambda:candidate(data,base,13))
    finally:
        if old is not None:
            GROUPS[13]=old
        else:
            del GROUPS[13]
    for case in range(11):
        d=deepcopy(data)
        h=d['host']
        if case==0: h['code']='b'*40
        if case==1: h['tests'][0]['a2']['gpu']=0
        if case==2: h['training']['a1']['gpu']=4
        if case==3: h['tests'].reverse()
        if case==4: h['tests'][1]['b2']['log']=h['tests'][0]['a2']['log']
        if case==5: h['training']['b2']['stage']=h['training']['b1']['stage']
        if case==6: h['tests'][1]['b1']['summary']=''
        if case==7: d['order'].reverse()
        if case==8: d['training']['a2']['stem']=d['training']['a1']['stem']
        if case==9: h['tests'][0].pop('b2')
        if case==10: h['plan']='0'*64
        reject(lambda:validate_host(d,cfg))
    reject(lambda:coordinates(12,order,code))
    reject(lambda:coordinates(30,order,code))
    reject(lambda:coordinates(13,order,'a'*39))
    print('PAIRED_JOBS_OK')


if __name__=='__main__':
    test()
