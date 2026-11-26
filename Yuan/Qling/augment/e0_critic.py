"""Previous-Critic start scores for E0: the critic of the line-following paper's deployed xArm7 policy ranks the pool candidates.
    python -m augment.e0_critic          # -> augment/runs/e0/critic.npz  (score (432, 128), -inf in the empty slots)
The critic lives in that paper's environment, which takes a path as a table of points 1 cm apart (straight continuation after
the end) and was trained with a 0.10 m pen.  Here it is given, unchanged: the same target path of each request resampled to its
table format, the request's cone, and an environment whose only change is the tool length (0.132 m, a copy of the deployed
configuration written to augment/runs/e0/critic_config.yaml).  The generator and the verifier never see this table.  The
requests, tool length and path shapes are outside what the critic was trained on; its row is reported with that note.
"""
import os, sys, time
import matplotlib; matplotlib.use('Agg')
import numpy as np, yaml
from . import gen as G, task as T, scene as SC, e0 as E
import emg.eval.records as rec          # noqa: E402  (read-only import of the paper's evaluation code)

OUT = E.OUT; DEP = f'{G.SLF}/runs/scratch480/deployed_xarm7'


def tables(rq):
    n = len(rq); g = rec.GRID; s = np.arange(g) * rec.STEP; pts = np.zeros((n, g, 3), np.float32); tan = np.zeros((n, g, 3), np.float32); nrm = np.tile(np.asarray(SC.AXIS_T, np.float32), (n, g, 1))
    for i, r in enumerate(rq):
        p, t = r.at(np.minimum(s, r.length)); over = np.maximum(s - r.length, 0.0)[:, None]; pts[i] = p + over * t[-1]; tan[i] = t
    return {'q0': np.zeros((n, 7), np.float32), 'p0': pts[:, 0], 'line_dir': tan[:, 0], 'n_target': nrm[:, 0], 'path_pts': pts, 'path_tan': tan, 'path_nrm': nrm,
            'figure_length': np.array([r.length for r in rq], np.float32), 'cone_deg': np.array([r.cone for r in rq], np.float32)}


def main():
    rq = E.reqs(); z = np.load(f'{OUT}/pool.npz'); cands = z['cands'].astype(np.float32); y = yaml.safe_load(open(f'{DEP}/config.yaml')); y['env']['tcp_offset'] = float(SC.TOOLS['marker']['tip'][2])
    cfg = f'{OUT}/critic_config.yaml'; yaml.safe_dump(y, open(cfg, 'w')); rec.EXTRA['augcrit'] = (cfg, 'scratch480/deployed_xarm7'); rec.log = lambda s: None
    spec = tables(rq); t0 = time.time(); score = rec.critic_scores('xarm7', 'jointwalk', spec, cands, len(rq), cands.shape[1], critic='augcrit'); dt = time.time() - t0
    np.savez_compressed(f'{OUT}/critic.npz', score=score, t=dt); print(f'critic scores of {int(np.isfinite(score).sum())} candidates in {dt:.1f} s; longest path {max(r.length for r in rq):.2f} m (table limit {rec.MAX_LEN:.0f} m)')


if __name__ == '__main__':
    main()
