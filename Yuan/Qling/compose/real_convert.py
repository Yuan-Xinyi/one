"""DROID tabular file (LeRobot conversion lerobot/droid_1.0.1, data/chunk-000/file-XXX.parquet) -> plain arrays.
Run isolated, with an interpreter that has pyarrow, on a downloaded file kept in its own folder:
    <python with pyarrow> -I compose/real_convert.py <file.parquet> <out.npz>
Kept per frame: episode index, timestamp, measured joint positions (7), measured tool pose (xyz + Euler angles, 6), commanded
tool pose (6), commanded joint position (7); per episode: first row, length, success flag, building.
"""
import sys
import numpy as np, pyarrow.parquet as pq

src, out = sys.argv[1], sys.argv[2]
cols = ['episode_index', 'timestamp', 'is_episode_successful', 'observation.state.joint_position', 'observation.state.cartesian_position', 'action.cartesian_position', 'action.joint_position', 'building']
t = pq.read_table(src, columns=cols); A = lambda c, dt: np.array(t[c].to_pylist(), dtype=dt)
ep = t['episode_index'].to_numpy(); first = np.nonzero(np.r_[True, ep[1:] != ep[:-1]])[0]; length = np.diff(np.r_[first, len(ep)])
np.savez_compressed(out, ep=ep, time=A('timestamp', np.float32).reshape(-1), q=A('observation.state.joint_position', np.float32), x=A('observation.state.cartesian_position', np.float32),
                    x_cmd=A('action.cartesian_position', np.float32), q_cmd=A('action.joint_position', np.float32), first=first, length=length,
                    success=np.array(t['is_episode_successful'].to_pylist()).astype(bool).reshape(-1)[first], building=np.array(t['building'].to_pylist()).reshape(-1)[first].astype(str))
print(len(first), 'episodes,', len(ep), 'frames ->', out)
