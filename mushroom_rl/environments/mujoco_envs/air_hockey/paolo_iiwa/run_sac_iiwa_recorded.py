"""Same experiment as air_hockey_paolo_iiwa_sac.py, plus a crash recorder (to debug the native abort inside mj_step).

The simulator state just before each of the last RING mj_step calls is written into a memory-mapped file
(crash_state_seed_<seed>.npy). A memmap lives in the OS page cache, so it survives an abort of the process.
After a crash, replay it with replay_crash.py.
Usage: python run_sac_iiwa_recorded.py --no-render --seed N
"""
import numpy as np

from mushroom_rl.environments.mujoco_envs.air_hockey.paolo_iiwa import air_hockey_paolo_iiwa as mod
from mushroom_rl.environments.mujoco_envs.air_hockey.paolo_iiwa import air_hockey_paolo_iiwa_sac as exp

RING = 64
_orig = mod.AirHockeyPaoloIIWAVel._simulation_pre_step
_rec = {}


def _recording_pre_step(self):
    _orig(self)
    d, m = self._data, self._model
    if 'mm' not in _rec:
        n = 1 + m.nq + 3 * m.nv + m.nu + 1
        _rec['mm'] = np.lib.format.open_memmap(_rec['path'], mode='w+', dtype=np.float64, shape=(RING, n))
        _rec['i'] = 0
    row = np.concatenate([[d.time], d.qpos, d.qvel, d.qacc_warmstart, d.qfrc_applied, d.ctrl, [_rec['i']]])
    _rec['mm'][_rec['i'] % RING, :len(row)] = row
    _rec['i'] += 1


mod.AirHockeyPaoloIIWAVel._simulation_pre_step = _recording_pre_step

if __name__ == '__main__':
    args = exp.parse_args()
    _rec['path'] = f'crash_state_seed_{args.seed}.npy'
    exp.experiment(n_epochs=200, n_steps=10000, n_episodes_test=25, render=args.render, use_cuda=args.use_cuda,
                   seed=args.seed)
