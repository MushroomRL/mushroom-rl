import pytest

pytest.importorskip("isaacsim")

import numpy as np
import torch

from mushroom_rl.utils import TorchUtils
from mushroom_rl.utils.isaac_sim import IsaacLauncher

# Isaac Sim has to be running before its environments can be imported
IsaacLauncher.launch(headless=True)

from mushroom_rl.environments.isaacsim_envs import CartPoleIsaac
from mushroom_rl.environments.isaacsim_envs import A1Isaac, Go2Isaac, HoneyBadgerIsaac, SilverBadgerIsaac
from mushroom_rl.environments.isaacsim_envs.quadruped.randomizer import QuadrupedRandomizationParams
from mushroom_rl.environments.isaacsim_envs.quadruped.commands import CommandGenerator, \
    VelocityCommandGenerator, UniformVelocityCommands, EllipticVelocityCommands
from mushroom_rl.utils.isaac_sim.torch_maths import quat_apply, wrap_to_pi


@pytest.fixture(autouse=True)
def reset_default_device():
    TorchUtils.set_default_device('cuda:0')
    yield
    TorchUtils.set_default_device('cpu')


def make_env(name, domain_randomization):
    if name == 'cartpole':
        return CartPoleIsaac(2)
    envs = dict(a1=A1Isaac, go2=Go2Isaac, honey_badger=HoneyBadgerIsaac, silver_badger=SilverBadgerIsaac)
    return envs[name](2, 1000, domain_randomization=domain_randomization)


def rollouts():
    return [pytest.param('cartpole', 1, True, id='cartpole'), pytest.param('a1', 12, True, id='a1'),
            pytest.param('go2', 12, True, id='go2'), pytest.param('honey_badger', 12, True, id='honey_badger'),
            pytest.param('silver_badger', 13, True, id='silver_badger'),
            pytest.param('honey_badger', 12, False, id='honey_badger-nominal'),
            pytest.param('silver_badger', 13, False, id='silver_badger-nominal')]


def run(env, n_joints):
    n_envs = env.info.n_envs
    obs_dim = len(env.info.observation_space.low)
    mask = torch.ones(n_envs, dtype=torch.bool, device='cuda:0')

    obs, _ = env.reset_all(mask)

    assert len(env.info.observation_space.high) == obs_dim
    assert isinstance(obs, torch.Tensor) and obs.is_cuda
    assert obs.shape == (n_envs, obs_dim)

    for i in range(20):
        action = torch.full((n_envs, n_joints), float(i >= 10), device='cuda:0')
        obs, reward, absorbing, _ = env.step_all(mask, action)

        for array in (obs, reward, absorbing):
            assert isinstance(array, torch.Tensor) and array.is_cuda
        assert obs.shape == (n_envs, obs_dim)
        assert reward.shape == (n_envs, )
        assert absorbing.shape == (n_envs, )

    env.stop()

    return obs.cpu().numpy()


def test_launcher_log_level():
    assert IsaacLauncher._log_args('info') == ["--/log/outputStreamLevel=Info", "--/app/enableStdoutOutput=true"]
    assert IsaacLauncher._log_args('warning') == ["--/log/outputStreamLevel=Warning",
                                                  "--/app/enableStdoutOutput=false"]

    with pytest.raises(ValueError):
        IsaacLauncher._log_args('debug')


def test_randomization_params():
    params = QuadrupedRandomizationParams()

    assert params["torque_limit_factor"] == 0.
    assert params["joint_damping"] == (0.0, 0.3)
    assert "p_gain_scale" in params
    assert "nominal_p_gain" not in params
    assert "torque_limt_factor" not in params

    overridden = QuadrupedRandomizationParams(torque_limit_factor=0.5, joint_damping=(0.1, 0.2))

    assert overridden["torque_limit_factor"] == 0.5
    assert overridden["joint_damping"] == (0.1, 0.2)
    assert overridden["p_gain_scale"] == (0.85, 1.15)
    assert params["torque_limit_factor"] == 0.

    with pytest.raises(ValueError):
        QuadrupedRandomizationParams(torque_limt_factor=0.5)

    with pytest.raises(KeyError):
        params["torque_limt_factor"]


@pytest.mark.parametrize('name, n_joints, domain_randomization', rollouts())
def test_rollout(name, n_joints, domain_randomization):
    np.random.seed(1)
    torch.manual_seed(1)

    env = make_env(name, domain_randomization)

    assert env.info.n_envs == 2
    for space in (env.info.observation_space, env.info.action_space):
        for bound in (space.low, space.high):
            assert isinstance(bound, torch.Tensor) and bound.is_cuda

    obs = run(env, n_joints)

    if domain_randomization:
        assert np.allclose(obs, np.load(f'tests/environments/isaacsim_envs/data/test_rollout_{name}.npy'))
    else:
        assert np.all(np.isfinite(obs))


@pytest.mark.parametrize('name', ['a1', 'go2', 'honey_badger', 'silver_badger'])
def test_foot_state(name):
    envs = dict(a1=A1Isaac, go2=Go2Isaac, honey_badger=HoneyBadgerIsaac, silver_badger=SilverBadgerIsaac)
    env = envs[name](2, 1000, domain_randomization=False, reward_weights=dict(feet_slide=-1.))
    mask = torch.ones(2, dtype=torch.bool, device='cuda:0')
    env.reset_all(mask)
    env.step_all(mask, torch.zeros(2, len(env.info.action_space.low), device='cuda:0'))
    helper = env._observation_helper

    foot_pos = helper.read_data("foot_pos")
    foot_vel = helper.read_data("foot_lin_vel")
    base_pos = helper.read_data("body_pos")

    assert foot_pos.shape == (2, 4, 3) and foot_vel.shape == (2, 4, 3)
    assert torch.all(foot_pos[..., 2] < base_pos[:, 2:3])
    assert torch.all((foot_pos[..., :2] - base_pos[:, None, :2]).norm(dim=-1) < 1.)
    assert torch.equal(helper.read_data("foot_pos", torch.tensor([1], device='cuda:0')), foot_pos[1:])
    assert torch.equal(helper.read_data("foot_lin_vel", torch.tensor([1], device='cuda:0')), foot_vel[1:])
    with pytest.raises(NotImplementedError):
        helper.write_data("foot_pos", foot_pos)

    env.stop()


def test_body_names():
    env = Go2Isaac(2, 1000, domain_randomization=False)
    scene_builder = env._scene_builder

    assert scene_builder.find_body_path("FL_foot") == "/Geometry/FL_foot"
    assert scene_builder.find_body_path("/Geometry/FL_foot") == "/Geometry/FL_foot"
    assert scene_builder.find_body_path("") == ""
    assert env._collision_helper._collision_groups["body"] == ["/Geometry/base_link"]
    with pytest.raises(AssertionError):
        scene_builder.find_body_path("FL_wing")

    env.stop()


def test_initial_states():
    np.random.seed(1)
    torch.manual_seed(1)

    env = CartPoleIsaac(2)
    mask = torch.ones(2, dtype=torch.bool, device='cuda:0')
    state = torch.tensor([[0.1, -0.2, 0.05, 0.3],
                          [-0.1, 0.2, -0.05, -0.3]], device='cuda:0')

    obs, _ = env.reset_all(mask, state)

    assert torch.allclose(obs, state)

    partial_mask = torch.tensor([False, True], device='cuda:0')
    partial_state = torch.tensor([[torch.nan, torch.nan, torch.nan, torch.nan],
                                  [0.2, 0.1, -0.1, 0.05]], device='cuda:0')

    obs, _ = env.reset_all(partial_mask, partial_state)

    assert torch.allclose(obs[0], state[0])
    assert torch.allclose(obs[1], partial_state[1])

    obs, _ = env.reset_all(mask)

    assert not torch.allclose(obs, state)
    env.stop()

    env = A1Isaac(2, 1000)
    state = torch.zeros(2, len(env.info.observation_space.low), device='cuda:0')

    with pytest.raises(ValueError):
        env.reset_all(mask, state)

    env.stop()


def test_set_domain_randomization():
    np.random.seed(1)
    torch.manual_seed(1)

    names = ('trunk_mass', 'trunk_inertia', 'trunk_com', 'torque_limit', 'max_joint_vel', 'joint_damping',
             'joint_stiffness', 'joint_armature', 'joint_friction')
    envs = torch.arange(2, device='cuda:0')
    mask = torch.ones(2, dtype=torch.bool, device='cuda:0')

    env = Go2Isaac(2, 1000, domain_randomization=False)
    env.set_domain_randomization(False)
    nominal = {name: env._observation_helper.read_data(name, envs).clone() for name in names}
    nominal_gains = (env._randomizer.p_gain.clone(), env._randomizer.d_gain.clone())
    env.reset_all(mask)
    nominal_friction = env._robots._physics_articulation_view.get_material_properties().numpy().copy()
    env.stop()

    env = Go2Isaac(2, 1000)
    env.reset_all(mask)
    env.reset_all(mask)
    randomized_mass = env._observation_helper.read_data('trunk_mass', envs).clone()

    env.set_domain_randomization(False)
    env.reset_all(mask)

    for name in names:
        assert torch.equal(env._observation_helper.read_data(name, envs), nominal[name]), name
    assert np.array_equal(env._robots._physics_articulation_view.get_material_properties().numpy(), nominal_friction)
    assert torch.equal(env._randomizer.p_gain, nominal_gains[0])
    assert torch.equal(env._randomizer.d_gain, nominal_gains[1])
    assert torch.all(env._randomizer.motor_strength == 1.) and torch.all(env._randomizer.position_offset == 0.)
    assert torch.all(env._randomizer.delay_steps == 0)

    env.set_domain_randomization(True)
    mass = env._observation_helper.read_data('trunk_mass', envs)

    assert not torch.equal(mass, nominal['trunk_mass']) and not torch.equal(mass, randomized_mass)
    env.stop()


def test_joint_friction_randomization():
    np.random.seed(1)
    torch.manual_seed(1)

    envs = torch.arange(2, device='cuda:0')
    mask = torch.ones(2, dtype=torch.bool, device='cuda:0')

    env = Go2Isaac(2, 1000, randomization_params=QuadrupedRandomizationParams(joint_friction_factor=0.1),
                   observed_randomization=('joint_friction', ))
    nominal = env._randomizer.default_parameters['joint_friction']
    env.reset_all(mask)
    friction = env._observation_helper.read_data('joint_friction', envs)
    ratio = friction / nominal

    assert torch.equal(friction, env._randomizer.seen_parameters['joint_friction'])
    assert torch.allclose(ratio[..., 1], ratio[..., 0]) and torch.allclose(ratio[..., 2], ratio[..., 0])
    assert torch.allclose(friction[0, 0], torch.tensor([0.21405327, 0.21405327, 0.10702664], device='cuda:0'))
    assert len(env._observation_helper.obs_idx_map['joint_friction']) == 36

    env.set_domain_randomization(False)
    env.reset_all(mask)

    assert torch.equal(env._observation_helper.read_data('joint_friction', envs), nominal.expand(2, -1, -1))
    env.stop()


def test_ground_friction_randomization():
    np.random.seed(1)
    torch.manual_seed(1)

    mask = torch.ones(2, dtype=torch.bool, device='cuda:0')

    env = Go2Isaac(2, 1000)
    env.reset_all(mask)
    material = torch.as_tensor(env._robots._physics_articulation_view.get_material_properties().numpy())

    assert torch.equal(material[:, :, :2], material[:, :1, :2].expand(-1, material.shape[1], -1))
    assert torch.allclose(material[..., 1] / material[..., 0], torch.full(material.shape[:2], 0.75 / 0.9))
    friction_test = torch.tensor(
        np.load('tests/environments/isaacsim_envs/data/test_ground_friction_randomization.npy'))

    assert torch.allclose(material[:, 0, :2], friction_test)
    env.stop()

    env = Go2Isaac(2, 1000, randomization_params=QuadrupedRandomizationParams(ground_friction_factor=0.))
    env.reset_all(mask)
    material = torch.as_tensor(env._robots._physics_articulation_view.get_material_properties().numpy())

    assert torch.all(material[..., 0] == np.float32(0.9)) and torch.all(material[..., 1] == np.float32(0.75))
    env.stop()


def test_command_generator():
    generator = CommandGenerator()

    with pytest.raises(NotImplementedError):
        generator.reset(None, None)
    with pytest.raises(NotImplementedError):
        generator.step(None, None)
    with pytest.raises(NotImplementedError):
        generator.commands
    with pytest.raises(NotImplementedError):
        generator.command_bounds
    with pytest.raises(NotImplementedError):
        VelocityCommandGenerator()._sample(None)

    generator = UniformVelocityCommands(max_command_ranges=dict(lin_vel_x=(-2., 1.5), ang_vel_z=(-1.5, 1.5)),
                                        command_ranges=dict(lin_vel_x=(-2., 0.)))

    assert generator.command_ranges == dict(lin_vel_x=(-2., 0.), lin_vel_y=(-1., 1.), ang_vel_z=(-1., 1.),
                                            heading=(-3.14, 3.14))
    assert torch.equal(generator.command_bounds, torch.tensor([2., 1., 1.5], device='cuda:0'))

    generator.command_ranges = dict(lin_vel_y=(-0.5, 0.5))

    assert generator.command_ranges["lin_vel_x"] == (-2., 0.) and generator.command_ranges["lin_vel_y"] == (-0.5, 0.5)

    with pytest.raises(ValueError):
        generator.command_ranges = dict(lin_vel_z=(-1., 1.))
    with pytest.raises(ValueError):
        generator.command_ranges = dict(lin_vel_x=(1., -1.))
    with pytest.raises(ValueError):
        generator.command_ranges = dict(lin_vel_x=(-2.5, 1.))
    with pytest.raises(ValueError):
        EllipticVelocityCommands(command_ranges=dict(ang_vel_z=(-4., 0.)))

    np.random.seed(1)
    torch.manual_seed(1)
    env = Go2Isaac(2, 1000, domain_randomization=False)

    assert isinstance(env.command_generator, UniformVelocityCommands)

    with pytest.raises(AttributeError):
        env.command_generator = UniformVelocityCommands()
    env.stop()


def test_reset_commands():
    np.random.seed(1)
    torch.manual_seed(1)

    mask = torch.ones(8, dtype=torch.bool, device='cuda:0')
    reset_mask = torch.tensor([True, True, True, True, False, False, False, False], device='cuda:0')
    action = torch.zeros(8, 12, device='cuda:0')
    generator = UniformVelocityCommands(rel_standing_envs=0.5)

    env = Go2Isaac(8, 1000, domain_randomization=False, command_generator=generator)
    env.reset_all(mask)
    for _ in range(30):
        env.step_all(mask, action)
    obs, _ = env.reset_all(reset_mask)
    commands = obs[:4][:, env.observation_indices('commands')]

    moving = torch.tensor([0, 2, 3], device='cuda:0')
    base_quat = env._observation_helper.read_data("body_rot", moving)
    forward = quat_apply(base_quat, torch.tensor([[1., 0., 0.]], device='cuda:0').repeat(3, 1))
    heading = torch.atan2(forward[:, 1], forward[:, 0])
    yaw_rate = torch.clip(0.5 * wrap_to_pi(generator._commands[moving, 3] - heading), -1., 1.)

    commands_test = torch.tensor(np.load('tests/environments/isaacsim_envs/data/test_reset_commands.npy'),
                                 device='cuda:0')

    assert torch.equal(commands[1], torch.zeros(3, device='cuda:0'))
    assert torch.equal(commands[moving, 2], yaw_rate)
    assert torch.allclose(commands, commands_test)
    assert torch.equal(generator._is_standing_env[:4], torch.tensor([False, True, False, False], device='cuda:0'))
    env.stop()


def test_elliptic_commands():
    np.random.seed(1)
    torch.manual_seed(1)

    mask = torch.ones(8, dtype=torch.bool, device='cuda:0')
    center = torch.tensor([-0.25, 0., 0.], device='cuda:0')
    half_width = torch.tensor([0.75, 1., 0.5], device='cuda:0')
    generator = EllipticVelocityCommands(frac_max_speed_envs=0.5, rel_heading_envs=0., command_dead_zone=0.,
                                         command_ranges=dict(lin_vel_x=(-1., 0.5), ang_vel_z=(-0.5, 0.5)))

    env = Go2Isaac(8, 1000, domain_randomization=False, command_generator=generator)
    env.reset_all(mask)
    commands = generator.commands
    radius = torch.sum(torch.square((commands - center) / half_width), dim=1)

    assert torch.all(radius <= 1. + 1e-6)
    commands_test = torch.tensor(np.load('tests/environments/isaacsim_envs/data/test_elliptic_commands.npy'),
                                 device='cuda:0')
    radius_test = torch.tensor(np.load('tests/environments/isaacsim_envs/data/test_elliptic_commands_radius.npy'),
                               device='cuda:0')

    assert torch.allclose(commands[:2], commands_test)
    assert torch.allclose(radius, radius_test)
    assert not torch.any(generator._is_heading_env)
    env.stop()


def test_termination_penalty():
    np.random.seed(1)
    torch.manual_seed(1)

    mask = torch.ones(2, dtype=torch.bool, device='cuda:0')
    absorbing = torch.tensor([True, False], device='cuda:0')

    env = Go2Isaac(2, 1000, reward_weights=dict(termination=-1000.))
    obs, _ = env.reset_all(mask)
    next_obs, _, _, _ = env.step_all(mask, torch.zeros(2, 12, device='cuda:0'))
    reward = env.reward(obs, torch.zeros(2, 12, device='cuda:0'), next_obs, absorbing)

    assert torch.allclose(env._extra_info_rewards['termination'], torch.tensor([-20., 0.], device='cuda:0'))
    assert torch.allclose(reward, torch.tensor([-20.7386818, -0.7288309], device='cuda:0'))
    env.stop()


def test_observed_randomization():
    np.random.seed(1)
    torch.manual_seed(1)

    env = A1Isaac(2, 1000)
    for name in ("p_gain", "torque_limit", "mass", "joint_damping"):
        assert name not in env._observation_helper.obs_idx_map
    env.stop()

    env = Go2Isaac(2, 1000)
    assert len(env._observation_helper.obs_idx_map["actual_delay"]) == 1
    assert len(env._observation_helper.obs_idx_map["joint_calib_offset"]) == 12
    for name in ("p_gain", "torque_limit", "mass", "joint_damping"):
        assert name not in env._observation_helper.obs_idx_map
    env.stop()

    env = A1Isaac(2, 1000, observed_randomization=("p_gain", "mass"))
    assert len(env._observation_helper.obs_idx_map["p_gain"]) == 12
    assert len(env._observation_helper.obs_idx_map["mass"]) == 1
    env.stop()

    with pytest.raises(ValueError):
        A1Isaac(2, 1000, observed_randomization=("p_gian", ))


def test_observation_indices():
    np.random.seed(1)
    torch.manual_seed(1)

    env = A1Isaac(2, 1000)

    assert torch.equal(env.observation_indices('base_lin_vel', 'base_ang_vel'),
                       torch.tensor([0, 1, 2, 3, 4, 5], device='cuda:0'))
    assert torch.equal(env.observation_indices('joint_pos'),
                       torch.tensor([6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17], device='cuda:0'))
    assert torch.equal(env.observation_indices('actions'),
                       torch.tensor([36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47], device='cuda:0'))

    with pytest.raises(ValueError):
        env.observation_indices('base_lin_vel', 'base_pos')

    env.stop()
