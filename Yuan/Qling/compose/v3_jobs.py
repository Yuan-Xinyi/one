"""Plan v3: a job is a table of rollouts (task row, start configuration, scenario columns) for one method and tolerance;
workers run parts of it in parallel.
    python -m compose.v3_jobs <job.npz> <part> <nparts>      # -> <job>_<part>of<nparts>.out.npz
Job fields: taskset ('test' | 'val' | 'train'), method, cone, task (N,), q0 (N,n), sc_<key> (N,...) scenario columns of
compose.v3_env, optional traj: 1 keeps the executed configurations every 2 cm (float16), 2 keeps them at every 10 % of the path.
"""
import glob, os, sys
import numpy as np
import compose.v3_env as v
import compose.exp0_a as A

D = 'compose/runs/v3'


def taskset(name):
    if name == 'test':
        return A.load('xarm7')
    z = np.load(f'{D}/jw_{name}/xarm7_tasks.npz')
    spec = {'q0': z['q0'], 'p0': z['pts'][:, 0], 'line_dir': z['tan'][:, 0], 'n_target': z['nrm'][:, 0], 'path_pts': z['pts'], 'path_tan': z['tan'], 'path_nrm': z['nrm'],
            'figure_length': z['length'].astype(np.float32)}
    return spec, z['q0'].astype(np.float32), z['length'].astype(np.float32)


def save_job(name, taskset_, method, cone, task, q0, traj=0, **sc):
    np.savez_compressed(f'{D}/jobs/{name}.npz', taskset=taskset_, method=method, cone=cone, task=np.asarray(task), q0=np.asarray(q0, np.float32), traj=traj,
                        **{f'sc_{k}': np.asarray(x) for k, x in sc.items()})
    return f'{D}/jobs/{name}.npz'


def worker(job, part, nparts):
    out = f'{job[:-4]}_{part}of{nparts}.out.npz'
    if os.path.exists(out):
        return
    z = np.load(job); ids = np.arange(len(z['task']))[part::nparts]; spec, _, L = taskset(str(z['taskset'])); method, cone = str(z['method']), int(z['cone'])
    CH = int(os.environ.get('V3_CHUNK', 1500)); res = {k: [] for k in ('stroke', 'ok', 'term', 'lay_arc')}; W = []
    if method.startswith('fore'):          # 'fore<seed>b<beta>+layer': the rule with foresight, predictor of that seed
        import compose.v3_pred as P
        sd, beta = method.split('+')[0][4:].split('b'); P.install(int(sd), float(beta)); method = 'fore+layer'
    for a in range(0, len(ids), CH):
        i = ids[a:a + CH]; t = z['task'][i]
        r = v.run('xarm7', {k: x[t] for k, x in spec.items()}, z['q0'][i], L[t], cone, method, dict({k[3:]: z[k][i] for k in z.files if k.startswith('sc_')}, L=L[t]))
        for k in res:
            res[k].append(r[k])
        if int(z['traj']) == 1:
            W.append(r['W'][:, ::2].astype(np.float16))          # every 2 cm
        if int(z['traj']) == 2:      # the executed configuration at 0 %, 10 %, ..., 90 % of the path (NaN where the run did not get there)
            gi = np.round(np.arange(10)[None] * 0.1 * L[t][:, None] / 0.01).astype(int); W.append(r['W'][np.arange(len(t))[:, None], gi])
    np.savez_compressed(out, ids=ids, **{k: np.concatenate(x) for k, x in res.items()}, **({'W': np.concatenate(W)} if W else {}))


def collect(name, keys=('stroke', 'ok')):
    """Results of a finished job in row order, or None while parts are missing."""
    job = f'{D}/jobs/{name}.npz'; parts = glob.glob(f'{job[:-4]}_*of*.out.npz')
    if not parts or len(parts) < int(parts[0].split('of')[-1].split('.')[0]):
        return None
    n = len(np.load(job)['task']); out = {}
    for p in parts:
        r = np.load(p)
        for k in keys:
            if k not in out:
                out[k] = np.zeros((n,) + r[k].shape[1:], r[k].dtype)
            out[k][r['ids']] = r[k]
    return out


if __name__ == '__main__':
    worker(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
