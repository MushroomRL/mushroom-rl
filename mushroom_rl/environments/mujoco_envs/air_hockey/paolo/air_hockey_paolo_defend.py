from mushroom_rl.environments.mujoco_envs.air_hockey.paolo.air_hockey_paolo_base import AirHockeyPaoloBase
from mushroom_rl.core import register_env
from enum import Enum

import numpy as np

class DefendType(Enum):
    NONE = 0
    FAIL = 1 # into our goal
    STOPPED = 2 # slowed down
    PASSED = 3 # passed middle bouncing away
    OUT = 4 # left table

@register_env
class AirHockeyPaoloDefend(AirHockeyPaoloBase):

    def __init__(self, gamma=0.99, horizon=500, **viewer_params):
        self.init_velocity_range = (1, 3)

        self.start_range = np.array([[0.29, 0.65], [-0.4, 0.4]])  # Table Frame
        # self.init_ee_range = np.array([[0.60, 1.25], [-0.4, 0.4]])  # Robot Frame

        super().__init__(gamma=gamma, horizon=horizon, **viewer_params)

    def setup(self, obs):
        puck_pos = np.random.rand(2) * (self.start_range[:, 1] - self.start_range[:, 0]) + self.start_range[:, 0]

        lin_vel = np.random.uniform(self.init_velocity_range[0], self.init_velocity_range[1])
        angle = np.random.uniform(-0.5, 0.5)

        yaw_vel = np.random.uniform(-10, 10, 1)[0]

        x = puck_pos[0]
        y = puck_pos[1]
        yaw = 0.

        z = 0.
        qw = np.cos(yaw / 2)
        qx = 0.
        qy = 0.
        qz = np.sin(yaw / 2)

        self._write_data("puck_pos", np.array([x, y, z, qw, qx, qy, qz]))

        vx = -np.cos(angle) * lin_vel
        vy = np.sin(angle) * lin_vel
        self._write_data("puck_vel", np.array([vx, vy, 0., 0., 0., yaw_vel]))

        super().setup(obs)

        self.absorb_type = DefendType.NONE

    def reward(self, state, action, next_state, absorbing):
        r = 0
        puck_pos, puck_vel, _ = self.get_puck(next_state)

        # This checks weather the puck is in our goal, heavy penalty if it is.
        # If absorbing the puck is out of bounds of the table.
        if absorbing:
            # puck position is behind table going to the negative side
            if puck_pos[0] + self.env_spec['table']['length'] / 2 < 0 and \
                    (np.abs(puck_pos[1]) - self.env_spec['table']['goal'] / 2) < 0:
                r = -100
            elif np.linalg.norm(puck_vel[:2]) < 0.1: # change from paolo's code, original: puck_vel[:1]
                # The puck has almost stopped, so the agent gets +150.
                # This uses the total speed puck_vel[:2], the same test as in is_absorbing, so
                # the reward and the end of the episode always agree on what "stopped" means.
                # Paolo's reward used only the x speed (puck_vel[:1]), which disagreed with his
                # own is_absorbing. That could give +150 to a puck that had passed the middle
                # line or left the table while still sliding sideways. Changed to keep parity.
                r = 150
        else:
            # If the puck bounced off the head walls, there is no reward.
            if puck_pos[0] <= -0.85 or puck_vel[0] > 0.3:
                r = -1
            # if the puck is no longer coming fast towards our side
            elif puck_vel[0] > -0.2:
                # Reward if the puck slows down on the defending side
                r = 0.3 - abs(puck_vel[0])
            else:
                # If we did not yet hit the puck, reward is controlled by the distance between end effector and puck
                # on the x axis
                ee_pos = self.get_ee()[0][:2]
                ee_des = np.array([-0.6, puck_pos[1]])
                dist_ee_puck = ee_des - ee_pos
                r = - np.linalg.norm(dist_ee_puck)

        # penalizes the joint position
        q = self.get_joints(next_state)[0]
        r -= 0.005 * np.linalg.norm(q - self.init_state)
        return r

    def is_absorbing(self, obs):
        puck_pos, puck_vel, _ = self.get_puck(obs)

        # If puck is over the middle line and moving towards opponent
        if puck_pos[0] > 0 and puck_vel[0] > 0:
            self.absorb_type = DefendType.PASSED
            return True

        if np.linalg.norm(puck_vel[:2]) < 0.1:
            self.absorb_type = DefendType.STOPPED
            return True

        if super().is_absorbing(obs):
            if puck_pos[0] < -self.env_spec['table']['length'] / 2 and \
                    abs(puck_pos[1]) < self.env_spec['table']['goal'] / 2:
                self.absorb_type = DefendType.FAIL
            else:
                self.absorb_type = DefendType.OUT
            return True

        return False

    def _is_success(self):
        return self.absorb_type == DefendType.STOPPED