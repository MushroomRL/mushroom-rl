from mushroom_rl.environments.mujoco_envs.air_hockey.paolo.air_hockey_paolo_base import AirHockeyPaoloBase
from enum import Enum
from mushroom_rl.core import register_env

import numpy as np

class AbsorbType(Enum):
    NONE = 0
    GOAL = 1
    UP = 2
    RIGHT = 3
    LEFT = 4
    BOTTOM = 5

@register_env
class AirHockeyPaoloHit(AirHockeyPaoloBase):

    def setup(self, obs):
        puck_pos = np.random.uniform([-0.7, -0.4, -np.pi], [-0.3, 0.4, np.pi])
        x = puck_pos[0]
        y = puck_pos[1]
        yaw = puck_pos[2]

        z = 0.
        qw = np.cos(yaw / 2)
        qx = 0.
        qy = 0.
        qz = np.sin(yaw / 2)

        self._write_data("puck_pos", np.array([x, y, z, qw, qx, qy, qz]))

        super().setup(obs)

        self.absorb_type = AbsorbType.NONE
        self.ee_puck_dist = np.inf
        self.dist_to_goal = np.inf


    def reward(self, state, action, next_state, absorbing):
        # self._debug_mallet_pos.append(self.get_ee()[0][:2].copy())

        # puck_pos = next_state[:2].copy()
        # puck_pos[0] += 1.51
        # puck_vel = next_state[3:5]

        puck_pos, _, _ = self.get_puck(next_state)
        puck_pos = puck_pos.copy()
        puck_pos[0] += 1.51

        if absorbing:
            r = 0
            factor = (1 - self.info.gamma ** self.info.horizon) / (1 - self.info.gamma)
            if self.absorb_type == AbsorbType.GOAL:
                r = 1.5 - (np.clip(abs(puck_pos[1]), 0, 0.1) * 5)
            elif self.absorb_type == AbsorbType.UP:
                r = (1 - np.clip(abs(puck_pos[1]) - 0.1, 0, 0.35) * 2)
            elif self.absorb_type == AbsorbType.LEFT:
                r = (0.3 - np.clip(2.43 - puck_pos[0], 0, 1) * 0.3)
            elif self.absorb_type == AbsorbType.RIGHT:
                r = (0.3 - np.clip(2.43 - puck_pos[0], 0, 1) * 0.3)
            r *= factor
        else:
            r = 0

            ee_pos = self.get_ee()[0][:2] + np.array([1.51, 0.])
            ee_puck_dist = np.linalg.norm(ee_pos - puck_pos)
            dist_to_goal = np.linalg.norm(np.array([2.43, 0]) - puck_pos)

            # if self.ee_puck_dist == np.inf:
            #     self.ee_puck_dist = ee_puck_dist
            # elif ee_puck_dist < self.ee_puck_dist:
            #     r += (self.ee_puck_dist - ee_puck_dist) * 50
            #     self.ee_puck_dist = ee_puck_dist

            if self.dist_to_goal == np.inf:
                self.dist_to_goal = dist_to_goal
            # elif dist_to_goal < self.dist_to_goal:
            r += (self.dist_to_goal - dist_to_goal) * 50
            self.dist_to_goal = dist_to_goal
            # if puck_pos[0] > 1.51:
            # r += 2 * np.clip(puck_vel[0], 0, 3)
        return r

    def is_absorbing(self, obs):
        # puck_pos = obs[:2].copy()
        # puck_pos[0] += 1.51
        # puck_vel = obs[3:5].copy()
        
        puck_pos, puck_vel, _ = self.get_puck(obs)
        puck_pos = puck_pos.copy()
        puck_pos[0] += 1.51
        puck_vel = puck_vel.copy()

        if puck_pos[0] < 0.58 or (puck_pos[0] < 0.63 and puck_vel[0] > 0.):
            self.absorb_type = AbsorbType.BOTTOM
            return True

        if puck_pos[0] > 2.43 or (puck_pos[0] > 2.39 and puck_vel[0] < 0):
            self.absorb_type = AbsorbType.UP
            if abs(puck_pos[1]) < 0.1:
                self.absorb_type = AbsorbType.GOAL
            return True

        if puck_vel[0] > 0. and puck_pos[0] > 1.51:
            if (puck_pos[1] > 0.45 and puck_vel[1] > 0.) or (puck_pos[1] > 0.42 and puck_vel[1] < 0.):
                self.absorb_type = AbsorbType.LEFT
                return True
            # NOTE: Paolo's code had a small bug here, the "-0.45 and puck_vel[1]" was "-0.45 and puck_vel[0]" in the line below.
            if (puck_pos[1] < -0.45 and puck_vel[1] < 0.) or (puck_pos[1] < -0.42 and puck_vel[1] > 0.):
                self.absorb_type = AbsorbType.RIGHT
                return True
        return False

    def _is_success(self):
        return self.absorb_type == AbsorbType.GOAL