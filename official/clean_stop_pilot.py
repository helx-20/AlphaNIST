"""Parse the one intact rank-81 record embedded in the AUDIT status line of the 512-row pilot."""
import hashlib
import runpy
import sys
from pathlib import Path
import clean_review as cr

TRACE='5ff4e9e1f2c8481cdbb996eda38452b9d65532b45a59fa07e46bd78a9dbd0e69'
RECORD='GROW_BEFORE_UPDATE 81 be19d8210500d4e7ae7b89142fa69678dcbb84a8502a25a50ef75c1b8e8fd568'
PREFIX='AUDIT 32 [0, 3234, 34, 3159, 0] lr'
END='\n 5.0625003495952114e-05\n'
FIELDS=cr.fields


def parse(log,key):
    if key=='GROW_BEFORE_UPDATE':
        assert hashlib.sha256(log.replace('\r\n','\n').replace('\r','\n').encode()).hexdigest()==TRACE
        line=PREFIX+RECORD+END
        assert log.count(line)==1 and log.count(key)==2
        log=log.replace(line,PREFIX+END[1:]+RECORD+'\n')
        assert log.count('\n'+RECORD+'\n')==1
    return FIELDS(log,key)


if __name__=='__main__':
    assert hashlib.sha256(Path('CleanBaseiGrowplainS80U8.log').read_bytes()).hexdigest()=='9c17c2bdfbf7b653cf70b69af5fbcac6d6a32114a4667a3ca691012b14f1236e'
    cr.fields=parse
    entry=sys.argv.pop(1)
    assert Path(entry).name in ('clean_review.py','clean_snapshot.py')
    if Path(entry).name=='clean_review.py':
        import json
        cr.torch.set_num_threads(2)
        _,home,shared,tag,version=sys.argv
        print(json.dumps(cr.audit(Path(home),Path(shared),tag,version,None,'-'),allow_nan=False,sort_keys=True))
    else:
        runpy.run_path(entry,run_name='__main__')
