from mushroom_rl.environments.mujoco_envs.air_hockey.single import AirHockeySingle
from mushroom_rl.core.spaces import Box
from mushroom_rl.environments.mujoco_envs.air_hockey.paolo.control import VelocityControl, VelocityControlIIWA, AccelerationControl

import numpy as np

class AirHockeyPaoloBase(VelocityControl, AirHockeySingle):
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

        # env_spec holds the stock MushroomRL table numbers (1.96, 1.02, 0.05). The Paolo XML table is
        # slightly different (1.948, 1.038, 0.04815), as in the challenge. Take the values from the model.
        self.env_spec['table']['length'] = 2 * half_length
        self.env_spec['table']['width'] = 2 * half_width
        self.env_spec['mallet']['radius'] = mallet_radius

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
        raise NotImplementedError

    def is_absorbing(self, obs):
        return super().is_absorbing(obs)

    def setup(self, obs):
        super().setup(obs)

        qvel_1 = self._data.joint("planar_robot_1/joint_1").qvel[0]
        qvel_2 = self._data.joint("planar_robot_1/joint_2").qvel[0]
        qvel_3 = self._data.joint("planar_robot_1/joint_3").qvel[0]

        self.q_vel_prev = np.array([qvel_1, qvel_2, qvel_3])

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
        success = self._is_success()

        return {'cost': np.concatenate([q_constr, link_constr]), 'success': success, 'q_cost': q_constr.max(), 'link_cost': link_constr.max(),
                        'puck_vel': np.linalg.norm(puck_vel), 'joint_vel': np.linalg.norm(dq)}

    def _is_success(self):
        return False