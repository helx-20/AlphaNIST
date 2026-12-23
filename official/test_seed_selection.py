import json
from pathlib import Path
from copy import deepcopy
from seed_selection import winner,entry


def reject(fn):
    try:
        fn()
    except (AssertionError,KeyError,TypeError):
        return
    raise AssertionError('accepted changed origin')


if __name__=='__main__':
    folder=Path(__file__).parent
    a,b=[json.loads((folder/f'develop{w}.json').read_bytes()) for w in (9,10)]
    ca,x=entry(a,9)
    cb,y=entry(b,10)
    assert ca==cb and winner(y+x)=='bandtotal'
    assert winner(x[1:3][::-1])=='band'
    assert winner([dict(v,net=1) for v in reversed(y+x)])=='bandweak'
    assert winner([dict(v,net=0) for v in x]) is None
    reject(lambda:winner(x+x))
    for change in (lambda r:r['records'][0]['models']['ordinary'].update(record='f'*64),
                   lambda r:r['training']['ordinary'].update(log='b'*64),
                   lambda r:r['records'][0]['models']['bytask'].pop('record'),
                   lambda r:r['order'].reverse(),
                   lambda r:r['contrasts']['bytask'].update(net=99)):
        r=deepcopy(b)
        change(r)
        reject(lambda:entry(r,10))
    print('SEED_SELECTION_OK')
