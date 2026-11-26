"""Development experiment: the stepper checks the hard conditions once more after the Newton correction of a step (experimental build
of the core, AUG_FAST_LIB).  E0 requests and the large-scale half of the development queue: sequential trying and the table pipeline."""
import numpy as np, sys, time, multiprocessing as mp
from augment import task as T, fast as F, fastver as FV, fastpipe as FP, planepipe as PP, throughput as TH, radial as RD, sheets as SH
_S = {}
def init():
    _S['f'] = F.Fast(); _S['v'] = FV.FastVer(); [(RD.load(c), SH.load(c, src='radial')) for c in (5.0, 15.0, 30.0)]; FP.table()
def one(job):
    sp, mode, rc = job; r = T.Request(sp['family'], sp['inst'], sp['a'], (sp['cx'], sp['cy']), sp['cone'], sp['psi'], sp['split'], sp['tool'], uid=sp['uid'])
    o = FP.solve(_S['f'], r, verifier=_S['v'], ik_iters=50, recheck=rc) if mode == 'seq' else PP.solve(_S['f'], r, k_max=int(mode[1:]), sheets=True, ret='point', verifier=_S['v'], table='radial', recheck=rc)
    return o['valid'], o['complete_invalid'], o['t_total'], o['attempts']
if __name__ == '__main__':
    reqs, cls = T.stream(10000, TH.SOURCES); big = [r for r, c in zip(reqs, cls) if c in (1, 3)]; e0 = T.e0_requests(); pool = mp.get_context('spawn').Pool(8, initializer=init); print('library', F.LIB)
    for name, rq in (('E0', e0), ('queue, large-scale classes', big)):
        specs = [dict(r.spec(), uid=r.uid) for r in rq]
        for mode in ('k1', 'k8', 'seq'):
            line = f'{name:28s} {mode:4s}:'
            for rc in (False, True):
                out = np.array(pool.map(one, [(s, mode, rc) for s in specs], chunksize=16), float); line += f" check {'on ' if rc else 'off'}: valid {int(out[:, 0].sum())}, complete paths rejected by the verifier {int(out[:, 1].sum())}, attempts {int(out[:, 3].sum())}, time {out[:, 2].sum():.1f} s |"
            print(line, flush=True)
