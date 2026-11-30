from mushroom_rl.core import register_env
from mushroom_rl.environments.mujoco_envs.air_hockey.single import AirHockeySingle
from mushroom_rl.core.spaces import Box
import numpy as np

from enum import Enum

from mushroom_rl.environments.mujoco_envs.air_hockey.paolo.control import VelocityControl, VelocityControlIIWA, AccelerationControl

class AbsorbType(Enum):
    NONE = 0
    GOAL = 1
    UP = 2
    RIGHT = 3
    LEFT = 4
    BOTTOM = 5

@register_env
class AirHockeyPaolo(VelocityControl, AirHockeySingle):
    filter_ratio = 0.274

    def __init__(self, gamma=0.99, horizon=300, env_noise=False, obs_noise=False, timestep=1 / 1000.,
                 n_intermediate_steps=20, **viewer_params):

        super().__init__(p_gain=[1500., 1000., 500.], d_gain=[50., 10., 1.], i_gain=[0., 0., 0.],
                        gamma=gamma, horizon=horizon, env_noise=env_noise, obs_noise=obs_noise,
                        timestep=timestep, n_intermediate_steps=n_intermediate_steps,
                        scene_file='single_paolo.xml', robot_file='planar_robot_1_paolo.xml', **viewer_params)

        puck_dof = self._model.joint("puck").dofadr[0]
        self._model.dof_damping[puck_dof:puck_dof + 6] = [0.005, 0.005, 0., 0., 0., 2e-6]

        self.init_state = np.array([-1.15570723, 1.30024401, 1.44280414])

        # assuming that the 5, 5 in the low is a typo, correcting it
        # self.mdp_info.observation_space = Box(high=np.concatenate([mdp_info.observation_space.high, [2, 1, 5, 5]]),
        #                                          low=np.concatenate([mdp_info.observation_space.high, [-2, -1, 5, 5]]))

        low, high = self.obs_helper.get_obs_limits()
        low = np.concatenate([low, [-2., -1., -5., -5.]])
        high = np.concatenate([high, [2., 1., 5., 5.]])
        self._mdp_info.observation_space = Box(low=low, high=high)

        # # Compute Link Constraint Bound
        # x_l = - self.env_info['robot']['base_frame'][0][0, 3] - (
        #         self.env_info['table']['length'] / 2 - self.env_info['mallet']['radius'])
        # y_l = - (self.env_info['table']['width'] / 2 - self.env_info['mallet']['radius'])
        # y_u = self.env_info['table']['width'] / 2 - self.env_info['mallet']['radius']
        # self.link_constr_ub = np.array([x_l, y_l, -y_u])

        base_x = self.agents[0]["frame"][0, 3]
        half_length = self._model.geom("rim_away_top").pos[0] - self._model.geom("rim_away_top").size[0]
        half_width = self._model.geom("rim_left").pos[1] - self._model.geom("rim_left").size[1]
        mallet_radius = self._model.geom("planar_robot_1/ee_collision").size[0]

        x_l = -base_x - (half_length - mallet_radius)
        y_l = -(half_width - mallet_radius)
        y_u = half_width - mallet_radius

        self.link_constr_ub = np.array([x_l, y_l, -y_u])

    @property
    def env_info(self):
        return {'robot': {
            'n_joints': 3,
            'joint_pos_limit': np.array(self.obs_helper.get_joint_pos_limits()),
            'joint_vel_limit': np.array(self.obs_helper.get_joint_vel_limits()),
            'robot_model': self.robot_model,
            'robot_data': self.robot_data,
        }}
    
    @property
    def actuator_joint_ids(self):
        return [self._model.joint("planar_robot_1/joint_1").id,
                self._model.joint("planar_robot_1/joint_2").id,
                self._model.joint("planar_robot_1/joint_3").id]

    def get_joints(self, obs):
        return self.obs_helper.get_joint_pos_from_obs(obs), self.obs_helper.get_joint_vel_from_obs(obs)
    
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

        qvel_1 = self._data.joint("planar_robot_1/joint_1").qvel[0]
        qvel_2 = self._data.joint("planar_robot_1/joint_2").qvel[0]
        qvel_3 = self._data.joint("planar_robot_1/joint_3").qvel[0]

        self.q_vel_prev = np.array([qvel_1, qvel_2, qvel_3])

        self.absorb_type = AbsorbType.NONE
        self.ee_puck_dist = np.inf
        self.dist_to_goal = np.inf

    def get_ee(self):
        ee_pos, _ = super().get_ee()
        ee_vel = self._data.body("planar_robot_1/body_ee").cvel.copy()
        return ee_pos, ee_vel

    def _modify_observation(self, obs):
        obs = super()._modify_observation(obs)
        new_obs = obs.copy()
        puck_pos, puck_vel, _ = self.get_puck(obs)
        ee_pos, ee_vel = self.get_ee()
        ee_pos[0] += 1.51
        ee_puck_pos = ee_pos[:2] - puck_pos[:2]
        ee_puck_vel = ee_vel[3:5] - puck_vel[:2]

        return np.concatenate([new_obs, ee_puck_pos, ee_puck_vel])

    def _create_observation(self, state):
        obs = super()._create_observation(state)
        q, dq = self.get_joints(obs)
        dq_filtered = self.filter_ratio * dq + (1 - self.filter_ratio) * self.q_vel_prev
        self.q_vel_prev = dq_filtered
        for i in range(3):
            self.obs_helper.get_from_obs(obs, "robot_1/joint_" + str(i + 1) + "_vel")[:] = dq_filtered[i]
        return obs


    def _modify_mdp_info(self, mdp_info):
        mdp_info = super()._modify_mdp_info(mdp_info)
        n = mdp_info.action_space.shape[0]
        mdp_info.action_space = Box(low=-np.ones(n), high=np.ones(n))
        return mdp_info

    def _create_info_dictionary(self, obs, action):
        q, dq = self.get_joints(obs)

        # q_constr = np.concatenate([-q + self.env_info['robot']['joint_pos_limit'][0] * 0.95,
        #                 q - self.env_info['robot']['joint_pos_limit'][1] * 0.95])
        low, high = self.env_info['robot']['joint_pos_limit']
        q_constr = np.concatenate([-q + low * 0.95, q - high * 0.95])

        # pos_offset = self.env_info['robot']['base_frame'][0][:3, 3]
        # ee_pos = self._data.body("planar_robot_1/body_ee").xpos - pos_offset
        # link_constr = (np.array([-ee_pos[0], -ee_pos[1], ee_pos[1]]) + self.link_constr_ub)
        ee_pos, _ = self.get_ee()
        ee_pos = ee_pos - self.agents[0]["frame"][:3, 3]
        link_constr = np.array([-ee_pos[0], -ee_pos[1], ee_pos[1]]) + self.link_constr_ub

        _, puck_vel, _ = self.get_puck(obs)
        success = self.absorb_type == AbsorbType.GOAL

        return {'cost': np.concatenate([q_constr, link_constr]), 'success': success, 'q_cost': q_constr.max(), 'link_cost': link_constr.max(),
                        'puck_vel': np.linalg.norm(puck_vel), 'joint_vel': np.linalg.norm(dq)}