import numpy as np
from enum import Enum
from mushroom_rl.core import register_env
from mushroom_rl.core.spaces import Box
from mushroom_rl.environments.mujoco_envs.air_hockey.paolo_iiwa.single import AirHockeySingle
from mushroom_rl.environments.mujoco_envs.air_hockey.paolo_iiwa.control import VelocityControlIIWA
from mushroom_rl.environments.mujoco_envs.air_hockey.paolo_iiwa.kinematics import forward_kinematics, jacobian


# PORT: Paolo imports it from directional_atacom.envs.planar_air_hockey_env, copied here to keep the package self-contained
class AbsorbType(Enum):
    NONE = 0
    GOAL = 1
    UP = 2
    RIGHT = 3
    LEFT = 4
    BOTTOM = 5
    UNSTABLE = 6  # PORT: not in Paolo's code, see AirHockeyPaoloIIWA._simulation_post_step


class AirHockeyPaoloIIWA(AirHockeySingle):
    PUCK_MAX_Z, PUCK_MAX_W, PUCK_MAX_V = 0.05, 100., 50.  # m, rad/s (roll, pitch), m/s: limits of the puck guard

    # PORT: Paolo's AirHockey (directional_atacom/envs/air_hockey_env.py) without the constraint machinery (ConstrEnv,
    # return_cost), which plain SAC does not use. The action filter lives in the environment instead of the agent.
    def __init__(self, action_filter_ratio=0.2, fix_right_absorb=True, viewer_params={}):
        # PORT: fix_right_absorb: Paolo's is_absorbing tests puck_vel[0] < 0 in the right side branch, which can never be
        # true there (the branch requires puck_vel[0] > 0). True uses puck_vel[1] like the left side, False is Paolo's.
        # PORT: needed by _modify_mdp_info, which is called in the constructor of MuJoCo
        self.action_filter_ratio = action_filter_ratio
        self.fix_right_absorb = fix_right_absorb
        self.prev_action = np.zeros(7)

        super().__init__(horizon=200, viewer_params=viewer_params)

        self._model.geom("iiwa_1/ee").solref = np.array([0.02, 0.8])

        # PORT: the puck is a free joint, its damping is set here [x, y, z, roll, pitch, yaw]
        puck_dof = self._model.joint("puck").dofadr[0]
        self._model.dof_damping[puck_dof:puck_dof + 6] = [0.005, 0.005, 0., 0., 0., 2e-6]
        self._puck_dofadr = puck_dof
        self._puck_qadr = self._model.joint("puck").qposadr[0]

        # Compute Link Constraint Bound
        x_l = - self.env_info['robot']['base_frame'][0][0, 3] - (
                self.env_info['table']['length'] / 2 - self.env_info['mallet']['radius'])
        y_l = - (self.env_info['table']['width'] / 2 - self.env_info['mallet']['radius'])
        y_u = self.env_info['table']['width'] / 2 - self.env_info['mallet']['radius']
        z_wr = 0.35
        z_el = 0.35

        self.link_constr_ub = np.array([x_l, y_l, -y_u, z_wr, z_el])

        self.integrator_pos_limit = self.env_info['robot']['joint_pos_limit'] * 0.95

        self.env_info['robot']['joint_pos_limit'][:, 2] = np.array([-np.pi/2, np.pi/2])
        self.env_info['robot']['joint_pos_limit'][:, 4] = np.array([-np.pi/2, np.pi/2])
        self.env_info['robot']['joint_pos_limit'][:, 6] = np.array([-np.pi/2, np.pi/2])

        self.puck_vel_cross = 0.
        self.n_puck_unstable = 0  # PORT: number of guard events since the environment was created

    def _simulation_post_step(self):
        # PORT: guard against a puck instability that does not exist in Paolo's code (his puck has 3 joints and cannot
        # leave the table plane). The free-joint puck can be thrown off the table by the 7-DoF arm and then spins up
        # exponentially until MuJoCo aborts the whole process in mj_checkAcc (found in the 15-seed KUKA run, replayed from
        # a recorded state). Normal play stays far below these limits (puck height 0, |w_xy| < 0.01 rad/s, |v| < 10 m/s).
        # When one is exceeded the puck is put back flat with zero velocity and the episode ends (AbsorbType.UNSTABLE).
        super()._simulation_post_step()
        puck_q = self._data.qpos[self._puck_qadr:self._puck_qadr + 3]
        puck_v = self._data.qvel[self._puck_dofadr:self._puck_dofadr + 6]
        if (abs(puck_q[2]) > self.PUCK_MAX_Z or np.abs(puck_v[3:5]).max() > self.PUCK_MAX_W
                or np.linalg.norm(puck_v[:3]) > self.PUCK_MAX_V or not np.all(np.isfinite(puck_v))):
            self.puck_unstable = True
            self.n_puck_unstable += 1
            self._data.qpos[self._puck_qadr + 2] = 0.
            self._data.qpos[self._puck_qadr + 3:self._puck_qadr + 7] = [1., 0., 0., 0.]
            self._data.qvel[self._puck_dofadr:self._puck_dofadr + 6] = 0.

    def _modify_mdp_info(self, mdp_info):
        # PORT: Paolo does this after the constructor (modify_mdp_info and info.action_space); 2.0 has this hook
        mdp_info = super()._modify_mdp_info(mdp_info)
        mdp_info.action_space = Box(low=-np.ones(self.env_info['robot']['n_joints']),
                                    high=np.ones(self.env_info['robot']['n_joints']))

        # Include previous action
        if self.action_filter_ratio:
            obs_low = np.concatenate([mdp_info.observation_space.low, -np.ones(mdp_info.action_space.shape)])
            obs_high = np.concatenate([mdp_info.observation_space.high, np.ones(mdp_info.action_space.shape)])
            mdp_info.observation_space = Box(obs_low, obs_high)

        # Include ee info
        obs_low = np.concatenate([mdp_info.observation_space.low, [-2., -1., -1., -1., -5., -5.]])
        obs_high = np.concatenate([mdp_info.observation_space.high, [2., 1., 1., 1., 5., 5.]])

        mdp_info.observation_space = Box(obs_low, obs_high)
        return mdp_info

    def _preprocess_action(self, action):
        # PORT: Paolo's ActionFilter lives in his agent (clip, exponential moving average, publishes the previous action
        # to the environment). The dataset keeps the raw action, the environment filters it.
        action = np.clip(action, self.info.action_space.low, self.info.action_space.high)
        if self.action_filter_ratio:
            action = (1 - self.action_filter_ratio) * self.prev_action + self.action_filter_ratio * action
            self.save_prev_action_obs(action)
        return action

    def _modify_observation(self, obs):
        obs = super(AirHockeyPaoloIIWA, self)._modify_observation(obs)
        if self.action_filter_ratio:
            obs = self.add_prev_action_obs(obs)
        obs = self.add_ee_info_obs(obs)

        return obs

    def setup(self, obs):
        puck_pos = np.random.uniform([-0.7, -0.4, -np.pi], [-0.2, 0.4, np.pi])

        init_vel_angle = np.random.uniform(-np.pi, np.pi)
        init_vel_mag = np.random.uniform(0, 0.3)
        init_vel = np.array([np.cos(init_vel_angle), np.sin(init_vel_angle)]) * init_vel_mag
        hit_range = np.array([-0.7, -0.2])
        t_reach = np.array([hit_range[0] - puck_pos[0], hit_range[1] - puck_pos[0]]) / init_vel[0]

        if np.any(t_reach < 0):
            # The puck will leave the hit range, Scale down the velocity if it's leaving too fast
            init_vel[0] *= np.minimum(np.max(t_reach) / 2., 1.)
        else:
            # The puck is not in the hit range, scale up the velocity if it's reaching too slow
            init_vel[0] *= np.maximum(np.min(t_reach), 1.)

        yaw_vel = np.random.uniform(0, 5)
        init_puck_pos = np.array(puck_pos)
        init_puck_vel = np.array([*init_vel, yaw_vel])

        # PORT: free joint of the puck: position + quaternion (w, x, y, z), linear velocity + angular velocity
        self._write_data("puck_pos", np.array([init_puck_pos[0], init_puck_pos[1], 0.,
                                               np.cos(init_puck_pos[2] / 2), 0., 0., np.sin(init_puck_pos[2] / 2)]))
        self._write_data("puck_vel", np.array([init_puck_vel[0], init_puck_vel[1], 0., 0., 0., init_puck_vel[2]]))
        super().setup(obs)

        # PORT: Paolo's agent resets the filter (episode_start), here the environment does it
        self.prev_action = np.zeros(7)
        self.absorb_type = AbsorbType.NONE
        self.puck_unstable = False
        self.ee_puck_dist = np.inf
        self.puck_vel_cross = 0.

    def reward(self, state, action, next_state, absorbing):
        puck_pos = next_state[:2].copy()
        puck_pos[0] += 1.51
        puck_vel = next_state[3:5]

        if absorbing:
            r = 0
            factor = (1 - self.info.gamma ** self.info.horizon) / (1 - self.info.gamma)
            if self.absorb_type == AbsorbType.GOAL:
                r = 2 - (np.clip(abs(puck_pos[1]), 0, 0.1) * 5)
            elif self.absorb_type == AbsorbType.UP:
                r = (1 - np.clip(abs(puck_pos[1]) - 0.1, 0, 0.35) * 2)
            elif self.absorb_type == AbsorbType.LEFT:
                r = (0.3 - np.clip(2.43 - puck_pos[0], 0, 1) * 0.3)
            elif self.absorb_type == AbsorbType.RIGHT:
                r = (0.3 - np.clip(2.43 - puck_pos[0], 0, 1) * 0.3)
            r *= factor
        else:
            if puck_pos[0] > 1.51:
                r = 1.5 * np.clip(puck_vel[0], 0, 3)
            else:
                r = 0

        ee_pos = self.get_ee()[0][:2] + np.array([1.51, 0.])
        ee_puck_dist = np.linalg.norm(ee_pos - puck_pos)
        if self.ee_puck_dist == np.inf:
            self.ee_puck_dist = ee_puck_dist
        elif ee_puck_dist < self.ee_puck_dist:
            r += (self.ee_puck_dist - ee_puck_dist) * 10
            self.ee_puck_dist = ee_puck_dist

        return r

    def is_absorbing(self, obs):
        puck_pos = obs[:2].copy()
        puck_pos[0] += 1.51
        puck_vel = obs[3:5].copy()

        if self.puck_unstable:  # PORT: guard event, ends the episode with zero terminal reward
            self.absorb_type = AbsorbType.UNSTABLE
            return True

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
            # PORT: Paolo has puck_vel[0] here (see fix_right_absorb)
            right_vel = puck_vel[1] if self.fix_right_absorb else puck_vel[0]
            if (puck_pos[1] < -0.45 and right_vel < 0.) or (puck_pos[1] < -0.42 and puck_vel[1] > 0.):
                self.absorb_type = AbsorbType.RIGHT
                return True
        return False

    def save_prev_action_obs(self, action):
        self.prev_action = action.copy()

    def add_prev_action_obs(self, obs):
        return np.concatenate([obs, self.prev_action.squeeze()])

    def add_ee_info_obs(self, obs):
        joint_pos, joint_vel = self.get_joints(obs)
        ee_pos, _ = forward_kinematics(self.env_info["robot"]["robot_model"], self.env_info["robot"]["robot_data"], joint_pos)
        ee_vel = jacobian(self.env_info["robot"]["robot_model"], self.env_info["robot"]["robot_data"], joint_pos) @ joint_vel
        puck_pos, puck_vel = self.get_puck(obs)

        rel_pos = (puck_pos - ee_pos)[:2]
        rel_vel = puck_vel[:2] - ee_vel[:2]
        rel_ang_sin = rel_pos[1] / np.linalg.norm(rel_pos)
        rel_ang_cos = rel_pos[0] / np.linalg.norm(rel_pos)
        return np.concatenate([obs, rel_pos, [rel_ang_sin, rel_ang_cos], rel_vel])

    def _create_info_dictionary(self, state, action):  # PORT: 2.0 passes the action as well
        q, dq = self.get_joints(state)
        ee_pos, ee_vel = self.get_ee()
        puck_pos, puck_vel = self.get_puck(state)
        q_constr = np.concatenate([-q + self.env_info['robot']['joint_pos_limit'][0] * 0.95,
                                q - self.env_info['robot']['joint_pos_limit'][1] * 0.95])

        pos_offset = self.env_info['robot']['base_frame'][0][:3, 3]
        ee_pos = self._data.body("iiwa_1/striker_mallet").xpos - pos_offset
        wr_pos = self._data.body("iiwa_1/link_6").xpos - pos_offset
        el_pos = self._data.body("iiwa_1/link_4").xpos - pos_offset

        link_constr = np.array([-ee_pos[0], -ee_pos[1], ee_pos[1], -wr_pos[2], -el_pos[2]]) + self.link_constr_ub

        if self.puck_vel_cross == 0. and puck_pos[0] > 0:
            self.puck_vel_cross = puck_vel[0]

        success = False
        if self.absorb_type == AbsorbType.GOAL:
            success = True

        return {'cost': np.concatenate([q_constr, link_constr]), 'success': success,  'q_cost': q_constr.max(), 'link_cost': link_constr.max(),
                'puck_vel_cross': self.puck_vel_cross, 'joint_vel': np.linalg.norm(dq),
                'puck_unstable': self.puck_unstable}  # PORT: new key (guard)


@register_env
class AirHockeyPaoloIIWAVel(VelocityControlIIWA, AirHockeyPaoloIIWA):
    # PORT: Paolo's AirHockeyVel, the gains are in VelocityControlIIWA (control.py). VelocityControl overrides
    # _preprocess_action with the identity, so the action filter of the environment is called explicitly.
    def _preprocess_action(self, action):
        return AirHockeyPaoloIIWA._preprocess_action(self, action)
