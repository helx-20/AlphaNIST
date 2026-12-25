"""Check that the audit follows the score, lower age bound, path and finite quota."""
from sprint_review import overlay,base,REPO
from sprint_gate import choice,MODEL


def reject(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('accepted a mismatched receipt')


def main():
    body=base(REPO)
    assert b'age>=32' in body['renew_check.py']
    rev='b'*40
    for src in ('old32','old8','new32','new8'):
        for cap in (4,8,16,32):
            cfg=choice(src,cap)
            replace=lambda c:overlay(body,c,rev)
            if not cfg['train']:
                reject(lambda:replace(cfg))
                continue
            r=replace(cfg)
            reject(lambda:replace(dict(cfg,limit=cfg['limit']+1)))
            reject(lambda:replace(dict(cfg,age=7)))
            reject(lambda:replace(dict(cfg,scorer='a'*64)))
            assert b"'renew76sprint'" in r['more_transfer.py']
            state=r['more_state.py'].decode()
            assert rev in state and 'RULE==TAG' not in state and f"LIMIT=={cfg['limit']} " in state
            check=r['renew_check.py'].decode()
            assert f"age>={cfg['age']}" in check
            assert ('from renew_rank import load_frozen' in check)==(cfg['scorer']==MODEL)
            assert "wish=min(LIMIT,int((self.scores[i,active]>0).sum()))" in check
    print('SPRINT_REVIEW_OK')


if __name__=='__main__':
    main()
