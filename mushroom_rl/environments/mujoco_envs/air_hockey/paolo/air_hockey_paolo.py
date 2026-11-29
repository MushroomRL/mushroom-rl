from mushroom_rl.core import register_env
from mushroom_rl.environments.mujoco_envs.air_hockey.single import AirHockeySingle

@register_env
class AirHockeyPaolo(AirHockeySingle):

    def __init__(self, gamma=0.99, horizon=300, env_noise=False, obs_noise=False, timestep=1 / 1000.,
                 n_intermediate_steps=20, **viewer_params):
        
        super().__init__(gamma=gamma, horizon=horizon, env_noise=env_noise, obs_noise=obs_noise,
                        timestep=timestep, n_intermediate_steps=n_intermediate_steps,
                        scene_file='single_paolo.xml', robot_file='planar_robot_1_paolo.xml', **viewer_params)

    def reward(self, state, action, next_state, absorbing):
        return 0