from mushroom_rl.core import register_env
from mushroom_rl.environments.mujoco_envs.air_hockey.single import AirHockeySingle
from mushroom_rl.core.spaces import Box
import numpy as np

from mushroom_rl.environments.mujoco_envs.air_hockey.paolo.control import VelocityControl, VelocityControlIIWA, AccelerationControl

@register_env
class AirHockeyPaolo(VelocityControl, AirHockeySingle):

    def __init__(self, gamma=0.99, horizon=300, env_noise=False, obs_noise=False, timestep=1 / 1000.,
                 n_intermediate_steps=20, **viewer_params):
        
        super().__init__(p_gain=[1500., 1000., 500.], d_gain=[50., 10., 1.], i_gain=[0., 0., 0.],
                        gamma=gamma, horizon=horizon, env_noise=env_noise, obs_noise=obs_noise,
                        timestep=timestep, n_intermediate_steps=n_intermediate_steps,
                        scene_file='single_paolo.xml', robot_file='planar_robot_1_paolo.xml', **viewer_params)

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
        return 0

    def _modify_mdp_info(self, mdp_info):
        mdp_info = super()._modify_mdp_info(mdp_info)
        n = mdp_info.action_space.shape[0]
        mdp_info.action_space = Box(low=-np.ones(n), high=np.ones(n))
        return mdp_info
