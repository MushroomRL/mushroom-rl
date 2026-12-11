from mushroom_rl.environments.mujoco_envs.air_hockey.paolo.air_hockey_paolo_base import AirHockeyPaoloBase
from mushroom_rl.core import register_env

import numpy as np

@register_env
class AirHockeyPaoloPrepare(AirHockeyPaoloBase):

    def __init__(self, gamma=0.99, horizon=500, **viewer_params):
        super().__init__(gamma=gamma, horizon=horizon, **viewer_params)

        width_high = self.env_spec['table']['width'] / 2 - self.env_spec['puck']['radius'] - 0.002
        width_low = self.env_spec['table']['width'] / 2 - self.env_spec['puck']['radius'] - \
                    self.env_spec['mallet']['radius'] * 2

        self.side_range = np.array([[-0.8, -0.2], [width_low, width_high]])
        self.bottom_range = np.array([[-0.94, -0.8], [self.env_spec['table']['goal'] / 2, width_high]])

        self.side_area = (self.side_range[0, 1] - self.side_range[0, 0]) * \
                         (self.side_range[1, 1] - self.side_range[1, 0])
        self.bottom_area = (self.bottom_range[0, 1] - self.bottom_range[0, 0]) * \
                           (self.bottom_range[1, 1] - self.bottom_range[1, 0])

    def setup(self, obs):
        if np.random.rand() >= self.side_area / (self.side_area + self.bottom_area):
            start_range = self.bottom_range
        else:
            start_range = self.side_range

        puck_pos = np.random.rand(2) * (start_range[:, 1] - start_range[:, 0]) + start_range[:, 0]
        puck_pos *= [1, [1, -1][np.random.randint(2)]]

        self._write_data("puck_pos", np.array([puck_pos[0], puck_pos[1], 0., 1., 0., 0., 0.]))

        super().setup(obs)

        self.success = False

    def reward(self, state, action, next_state, absorbing):
        puck_pos, puck_vel, _ = self.get_puck(next_state)
        puck_pos = puck_pos[:2]
        puck_vel = puck_vel[:2]
        ee_pos = self.get_ee()[0][:2]

        if absorbing and abs(puck_pos[1]) < 0.3 and -0.8 < puck_pos[0] < -0.2:
            return 10
        elif absorbing:
            return -10
        else:
            if not self.has_hit:
                # encourage make contact
                dist_ee_puck = np.linalg.norm(puck_pos - ee_pos)
                vec_ee_puck = (puck_pos - ee_pos) / dist_ee_puck
                if puck_pos[0] > -0.65:
                    cos_ang = np.clip(vec_ee_puck @ np.array([0, np.copysign(1, puck_pos[1])]), 0, 1)
                else:
                    cos_ang_side = np.clip(vec_ee_puck @ np.array([np.copysign(0.05, -0.5 - puck_pos[0]),
                                                                   np.copysign(0.8, puck_pos[1])]), 0, 1)
                    cos_ang_bottom = np.clip(vec_ee_puck @ np.array([-1, 0]), 0, 1)
                    cos_ang = max([cos_ang_side, cos_ang_bottom])
                r = - dist_ee_puck / 2 + (cos_ang - 1) * 0.5
            else:
                # Fixed from the original, which had puck_pos[1] < 0.3 without abs. Then a puck on the
                # negative y side always passed the test, even far from the center line, and got a
                # negative reward from (0.3 - abs(y)). With abs the test is symmetric, so the
                # shaping only applies when the puck is within 0.3 of the center line on either side.
                if -0.5 < puck_pos[0] < -0.2 and abs(puck_pos[1]) < 0.3: # original code had puck_pos[1], no abs(...)
                    r = np.clip(np.abs(-0.5 - puck_pos[0]) / 2, 0, 1) + (0.3 - np.abs(puck_pos[1]))
                else:
                    r = 0

                q = self.get_joints(next_state)[0]
                r -= 0.005 * np.linalg.norm(q - self.init_state)
        return r

    def is_absorbing(self, obs):
        puck_pos, puck_vel, _ = self.get_puck(obs)
        if puck_pos[0] > 0 or np.abs(puck_pos[1]) < 1e-2:
            self.success = -0.8 < puck_pos[0] < -0.2   # success only if the puck stopped near the center line in the good x range
            return True
        return super().is_absorbing(obs)

    def _is_success(self):
        return self.success