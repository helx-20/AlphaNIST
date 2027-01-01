"""Parse the one intact rank-81 record embedded in the AUDIT status line of the 512-row pilot."""
import hashlib
import runpy
import sys
from pathlib import Path
import clean_review as cr

TRACE='6c96d10cf690058822a574650b8771dfc962c522fd78cd08c8483d04860a015a'
RECORD='GROW_BEFORE_UPDATE 81 be19d8210500d4e7ae7b89142fa69678dcbb84a8502a25a50ef75c1b8e8fd568'
PREFIX='AUDIT 32 [0, 2425, 31, 2237, 0] lr '
END='\n5.0625003495952114e-05\n'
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
    assert hashlib.sha256(Path('CleanBothhGrowplainS80U8.log').read_bytes()).hexdigest()=='f1e4c93ef7b04c0937594fd804c8e353bb4e10750f40d01d0a73bd6c8e3974b7'
    cr.fields=parse
    entry=sys.argv.pop(1)
    assert Path(entry).name in ('twenty_review.py','clean_snapshot.py')
    runpy.run_path(entry,run_name='__main__')
