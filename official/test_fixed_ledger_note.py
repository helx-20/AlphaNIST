"""Check serialized ledgers, then independently corrupt training claims one at a time."""
from copy import deepcopy
from pathlib import Path
import json
import sys
from fixed_ledger_note import TAGS,verify,cohort,load_pair,check_transition,verify_replay


def run(root,first,short=False):
    if short:
        load_pair(root,first,36)
    else:
        cohort(root,first)
    errors=0
    if not short and first==76:
        before,after=cohort(root,74),cohort(root,76)
        check_transition(before,after)
        record=json.loads((root/'RenewFixedplainS76U4000.json').read_bytes())
        verify_replay(record)
        item=record['refresh'][0]
        item['sha'],item['fit']['current']=item['fit']['current'],item['sha']
        try:
            verify_replay(record)
        except AssertionError:
            errors+=1
        else:
            raise AssertionError('interchanged file and model digests')
        for tag in TAGS:
            for key in ('start','optimizer','arm'):
                case=deepcopy(after)
                branch=case['arms'][tag]
                if key=='start':
                    branch['start']='f'*64
                elif key=='optimizer':
                    branch['model']['optimizer_steps']-=20
                else:
                    branch['start']=before['arms'][TAGS[1-TAGS.index(tag)]]['model']['sha']
                try:
                    check_transition(before,case)
                except AssertionError:
                    errors+=1
                else:
                    raise AssertionError((tag,key,'accepted invalid restart'))
    for n in ([36] if short else [36,4000]):
        suffix=f'S{first}U{n}.json'
        u=json.loads((root/('fixedCompare'+suffix)).read_bytes())['comparison']
        a=json.loads((root/('fixedLedger'+suffix)).read_bytes())
        for i,tag in enumerate(TAGS):
            z=json.loads((root/('Renew'+tag.capitalize()+suffix)).read_bytes())
            for bad in ('seeds','batch','header','stem'):
                change=deepcopy(z)
                if bad=='seeds':
                    change['ranks'][0]['seed']+=1
                elif bad=='batch':
                    change['first'][1][1]='0'*64
                elif bad=='header':
                    change['first']=[[str(first)],[str(first+1)]]
                else:
                    change['stem']+='x'
                try:
                    verify(a['arms'][tag],change,u,first,n,i)
                except AssertionError:
                    errors+=1
                else:
                    raise AssertionError((first,n,tag,bad))
            paths=[('opportunities','actual'),('opportunities','possible'),('opportunities','actual_full'),
                   ('opportunities','actual_empty'),('opportunities','checks'),('opportunities','nominal'),
                   ('draws',),('post_final',),('by_task',3,'selected'),('total','steps'),('total','extra'),
                   ('mature','opposite'),('mature','plain','mean'),('mature','normalized','paired'),
                   ('periods',0,'roots'),('ages',2,'once'),('tasks',0,'actual_copy')]
            if n==4000:
                paths.extend([('time','seconds'),('time','collect'),('time','rows',0,'end')])
            for path in paths:
                row=deepcopy(a['arms'][tag])
                x=row
                for key in path[:-1]:
                    x=x[key]
                x[path[-1]]+=234
                try:
                    verify(row,z,u,first,n,i)
                except AssertionError:
                    errors+=1
                else:
                    raise AssertionError((first,n,tag,path))
    print('PILOT_RECEIPTS_OK' if short else 'FIXED_RECEIPTS_OK',first,errors)


if __name__=='__main__':
    assert sys.argv[3:] in ([],['pilot'])
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3:]==['pilot'])
