"""Development experiment: the level at which the correction layer stops the margins from shrinking (m_safe; 0.1 = the cone is
used up to 90 %).  Table pipeline (third version) on the large-scale half of the development queue and on the E0 requests."""
import numpy as np, sys, time, multiprocessing as mp
from augment import task as T, fast as F, fastver as FV, planepipe as PP, throughput as TH, radial as RD, sheets as SH
_S = {}
def init():
    _S['f'] = F.Fast(); _S['v'] = FV.FastVer(); [(RD.load(c), SH.load(c, src='radial')) for c in (5.0, 15.0, 30.0)]
def one(job):
    sp, ms, k = job; r = T.Request(sp['family'], sp['inst'], sp['a'], (sp['cx'], sp['cy']), sp['cone'], sp['psi'], sp['split'], sp['tool'], uid=sp['uid']); o = PP.solve(_S['f'], r, k_max=k, sheets=True, ret='point', verifier=_S['v'], table='radial', m_safe=ms)
    return o['valid'], o['complete_invalid'], o['t_total'], o['t_verify'], (o['stats']['max_cone_deg'] / r.cone) if o['valid'] else np.nan
if __name__ == '__main__':
    reqs, cls = T.stream(10000, TH.SOURCES); big = [r for r, c in zip(reqs, cls) if c in (1, 3)]; e0 = T.e0_requests(); pool = mp.get_context('spawn').Pool(8, initializer=init)
    for name, rq in (('queue, large-scale classes', big), ('E0', e0)):
        specs = [dict(r.spec(), uid=r.uid) for r in rq]
        for ms in (0.1, 0.05, 0.02, 0.0):
            line = f'{name:28s} m_safe {ms:4.2f}:'
            for k in (1, 8):
                out = np.array(pool.map(one, [(s, ms, k) for s in specs], chunksize=16), float); line += f' attempts <= {k}: valid {int(out[:, 0].sum())}, rejected by the verifier {int(out[:, 1].sum())}, time {out[:, 2].sum():.1f} s (verify {out[:, 3].sum():.1f});'
            line += f' share of the cone used by valid paths: median {np.nanmedian(out[:, 4]):.2f}, 90% {np.nanpercentile(out[:, 4], 90):.3f}'; print(line, flush=True)
