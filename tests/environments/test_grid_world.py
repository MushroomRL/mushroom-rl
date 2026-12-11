import numpy as np
import pytest

from mushroom_rl.core import Environment
from mushroom_rl.environments.finite_mdp import FiniteMDP
from mushroom_rl.environments.grid_world import GridWorld
from mushroom_rl.environments.grid_world_van_hasselt import GridWorldVanHasselt
from mushroom_rl.environments.simple_chain import SimpleChain
from mushroom_rl.environments.taxi import Taxi
from mushroom_rl.solvers.dynamic_programming import value_iteration, policy_iteration
from mushroom_rl.utils.viewer import Viewer


def test_from_file(tmp_path):
    path = tmp_path / 'three_by_three.txt'
    path.write_text('S..\n'
                    '...\n'
                    '..G\n')

    from_file = GridWorld.from_file(str(path))
    from_size = GridWorld.from_size(height=3, width=3, goal=(2, 2), start=(0, 0))

    assert np.array_equal(from_file.grid_map, from_size.grid_map)
    assert np.array_equal(from_file.cell_list, from_size.cell_list)
    assert np.array_equal(from_file.p, from_size.p)
    assert np.array_equal(from_file.r, from_size.r)
    assert np.array_equal(from_file.iota, from_size.iota)

    path = tmp_path / 'no_newline.txt'
    path.write_text('S..\n'
                    '...\n'
                    '..G')

    env = GridWorld.from_file(str(path))

    assert env.grid_map.shape == (1, 3, 3)
    assert env.info.observation_space.n == 9

    path = tmp_path / 'ragged.txt'
    path.write_text('S..\n'
                    '....\n'
                    '..G\n')

    with pytest.raises(ValueError):
        GridWorld.from_file(str(path))

    path = tmp_path / 'blank.txt'
    path.write_text('S..\n'
                    '\n'
                    '..G\n')

    with pytest.raises(ValueError):
        GridWorld.from_file(str(path))

    path = tmp_path / 'trailing.txt'
    path.write_text('S..\n'
                    '...\n'
                    '..G\n'
                    '\n'
                    '\n')

    env = GridWorld.from_file(str(path))

    assert env.grid_map.shape == (1, 3, 3)


def test_structure():
    env = GridWorld.from_file('tests/environments/data/grid.txt', prob=.9)

    assert env.info.observation_space.n == 11
    assert env.grid_map.shape == (1, 6, 5)

    hole = np.argwhere((env.cell_list == [0, 1, 3]).all(axis=1)).item()
    goal = np.argwhere((env.cell_list == [0, 4, 1]).all(axis=1)).item()

    assert (env.p[hole, :, hole] == 1.).all()
    assert (env.p[goal, :, goal] == 1.).all()
    assert env.p[0, 0, 0] == 1.

    env = GridWorld.from_size(height=3, width=3, goal=(2, 2), start=(0, 0))

    states = np.arange(env.info.observation_space.n)
    absorbing = (env.p[states, :, states] == 1.).all(axis=1)

    assert (env.p.sum(axis=2) == 1.).all()
    assert np.array_equal(np.argwhere(absorbing).ravel(), np.array([8]))
    assert not np.any(env.r[8])

    env.reset(np.array([5]))
    _, reward, absorbing, _ = env.step(np.array([1]))

    assert absorbing and reward == 1.

    next_state, reward, absorbing, _ = env.step(np.array([0]))

    assert next_state.item() == 8 and absorbing and reward == 0.

    p = np.zeros((2, 1, 2))
    p[0, 0, 0] = 0.9999999999999999
    p[1, 0, 1] = 1.

    env = FiniteMDP(p, np.ones((2, 1, 2)), horizon=10)

    assert env.p[0, 0, 0] == 1.
    assert not np.any(env.r[0])

    env = GridWorld.from_file('tests/environments/data/grid.txt', prob=.9)

    assert env._cell_of(0) == (1, 1)
    assert env._cell_of(5) == (2, 3)
    assert env._cell_of(10) == (4, 3)

    for state in range(env.info.observation_space.n):
        assert env._cell_of(state) == tuple(env.cell_list[state, 1:])

    env = GridWorld.from_size(height=3, width=3, goal=(2, 2), start=(0, 0))

    assert np.allclose(env._cell_center(0, 0), [.5, 2.5])
    assert np.allclose(env._cell_center(2, 2), [2.5, .5])


def test_render():
    with pytest.warns(UserWarning):
        env = FiniteMDP(np.full((2, 1, 2), .5), np.zeros((2, 1, 2)), viewer_shape=(100, 100))

    env.reset()

    assert env.render() is None
    assert env.render(record=True) is None

    grid = GridWorld.from_size(50, 50, (49, 49))

    assert grid._viewer is not None
    assert grid._viewer.size == (1080, 1080)

    with pytest.warns(UserWarning):
        too_big = GridWorld.from_size(55, 55, (54, 54))

    assert too_big._viewer is None

    with pytest.raises(AssertionError):
        Viewer(10, 10, min_scale=0)

    with pytest.raises(AssertionError):
        FiniteMDP(np.full((6, 2, 6), 1 / 6), np.zeros((6, 2, 6)), min_scale=0)

    short = FiniteMDP(np.full((6, 2, 6), 1 / 6), np.zeros((6, 2, 6)))
    wrapped = FiniteMDP(np.full((600, 2, 600), 1 / 600), np.zeros((600, 2, 600)))

    assert short._n_rows == 2 and short._n_columns == 4
    assert short._viewer.size == (500, 250)
    assert short._cell_of(5) == (1, 1)

    assert wrapped._n_rows == 19 and wrapped._n_columns == 33
    assert wrapped._viewer.size == (1320, 760)
    assert wrapped._cell_of(72) == (2, 6)


def test_invalid(tmp_path):
    path = tmp_path / 'empty.txt'
    path.write_text('')

    with pytest.raises(AssertionError):
        GridWorld.from_file(str(path))

    path = tmp_path / 'unknown.txt'
    path.write_text('S.?\n'
                    '..G\n')

    with pytest.raises(ValueError):
        GridWorld.from_file(str(path))

    path = tmp_path / 'no_goal.txt'
    path.write_text('S..\n'
                    '...\n')

    with pytest.raises(AssertionError):
        GridWorld.from_file(str(path))

    path = tmp_path / 'no_start.txt'
    path.write_text('...\n'
                    '..G\n')

    with pytest.raises(AssertionError):
        GridWorld.from_file(str(path))

    with pytest.raises(AssertionError):
        FiniteMDP(np.zeros((3, 2, 3)), np.zeros((3, 2, 3)))

    p = np.zeros((2, 1, 2))
    p[1, 0, 1] = 1.

    for row in ([0., .5], [0., 1e-18], [.5, 0.]):
        p[0, 0] = row

        with pytest.raises(AssertionError):
            FiniteMDP(p, np.zeros_like(p), horizon=10)


def test_dynamic_programming():
    env = GridWorld.from_file('tests/environments/data/grid.txt', prob=.9)

    value_vi = value_iteration(env.p, env.r, env.info.gamma, 1e-10)
    value_pi, policy_pi = policy_iteration(env.p, env.r, env.info.gamma)

    value_test = np.load('tests/environments/data/test_dynamic_programming.npy')

    assert np.allclose(value_vi, value_test)
    assert np.allclose(value_pi, value_test)
    assert np.array_equal(policy_pi, np.array([1, 1, 0, 3, 1, 1, 1, 1, 0, 2, 2]))


def test_van_hasselt(tmp_path):
    np.random.seed(3)
    env = GridWorldVanHasselt()

    assert env.info.observation_space.n == 10
    assert len(env.cell_list) == env.info.observation_space.n
    assert env._get_state_id(np.array([0, 0, 2])) == 2
    assert env.r[0, 0, 0] == -1.
    assert env.r[2, 0, 9] == 5.
    assert env.p[2, 0, 9] == 1.
    assert (env.p[9, :, 9] == 1.).all()
    assert not np.any(env.r[9])

    value = value_iteration(env.p, env.r, env.info.gamma, 1e-12)
    gamma = env.info.gamma

    assert np.allclose(value[np.argmax(env.iota)], 5 * gamma ** 4 - sum(gamma ** k for k in range(4)))

    rewards = []
    env.reset(np.array([6]))
    for i in range(50):
        _, reward, absorbing, _ = env.step([np.random.randint(env.info.action_space.n)])
        rewards.append(reward)
        if absorbing:
            break

    assert set(rewards[:-1]).issubset({-12., 10.})
    assert absorbing and rewards[-1] == 5.

    path = tmp_path / 'walls.txt'
    path.write_text('S#.\n'
                    '.#.\n'
                    '..G\n')

    env = GridWorldVanHasselt.from_file(str(path))

    assert env.info.observation_space.n == 8
    assert np.array_equal(env.cell_list[-1], [0, 2, 2])
    assert (env.p[env._get_state_id(np.array([0, 2, 2])), :, -1] == 1.).all()
    assert not np.any(env.r[-1])

    path = tmp_path / 'hole.txt'
    path.write_text('S.*\n'
                    '...\n'
                    '..G\n')

    with pytest.raises(AssertionError):
        GridWorldVanHasselt.from_file(str(path))

    path = tmp_path / 'two_goals.txt'
    path.write_text('S.G\n'
                    '...\n'
                    '..G\n')

    with pytest.raises(AssertionError):
        GridWorldVanHasselt.from_file(str(path))

    grid_world = GridWorld.generate(height=4, width=5)
    van_hasselt = GridWorldVanHasselt.generate(height=4, width=5)

    assert np.array_equal(np.argwhere(grid_world.grid_map[0] == 'S'), [[0, 0]])
    assert np.array_equal(np.argwhere(grid_world.grid_map[0] == 'G'), [[3, 4]])

    assert np.array_equal(np.argwhere(van_hasselt.grid_map[0] == 'S'), [[3, 0]])
    assert np.array_equal(np.argwhere(van_hasselt.grid_map[0] == 'G'), [[0, 4]])


def test_taxi():
    env = Taxi.generate()

    assert env.grid_map.shape == (8, 6, 7)
    assert env.info.observation_space.n == 252

    start = np.argmax(env.iota)
    passenger = np.argwhere((env.cell_list == [1, 0, 2]).all(axis=1)).item()
    below_passenger = np.argwhere((env.cell_list == [0, 1, 2]).all(axis=1)).item()

    assert np.array_equal(env.cell_list[start], [0, 0, 0])
    assert env.p[below_passenger, 0, passenger] == .9
    assert (env.p.sum(axis=2) == 1.).all()
    assert np.array_equal(np.unique(env.r), np.array([0., 1., 3., 15.]))

    env = Taxi.from_size(height=3, width=3, goal=(2, 2), goal_rewards=(0,))

    center = np.argwhere((env.cell_list == [0, 1, 1]).all(axis=1)).item()
    up = np.argwhere((env.cell_list == [0, 0, 1]).all(axis=1)).item()
    left = np.argwhere((env.cell_list == [0, 1, 0]).all(axis=1)).item()
    right = np.argwhere((env.cell_list == [0, 1, 2]).all(axis=1)).item()

    expected = np.zeros(env.info.observation_space.n)
    expected[up] = .9
    expected[left] = .05
    expected[right] = .05

    assert np.allclose(env.p[center, 0], expected)

    env = Taxi.from_size(height=3, width=3, goal=(2, 2), passengers=((0, 2), (2, 0)), goal_rewards=(0, 1, 5))

    assert env.grid_map.shape == (4, 3, 3)
    assert env.info.observation_space.n == 32
    assert np.array_equal(np.unique(env.grid_map), np.array(['.', 'G', 'P', 'S']))
    assert np.array_equal(np.unique(env.r), np.array([0., 1., 5.]))
    assert (env.p.sum(axis=2) == 1.).all()

    env = Taxi.generate(height=4, width=5)

    assert np.array_equal(np.argwhere(env.grid_map[0] == 'S'), [[0, 0]])
    assert np.array_equal(np.argwhere(env.grid_map[0] == 'G'), [[3, 4]])
    assert np.array_equal(np.argwhere(env.grid_map[0] == 'P'), [[0, 4], [3, 0]])
    assert np.array_equal(np.unique(env.r), np.array([0., 1., 3.]))

    with pytest.raises(AssertionError):
        Taxi.generate(height=4)

    for layout in (dict(goal=(0, 0)), dict(start=(1, 1)), dict(passengers=((2, 2),))):
        with pytest.raises(AssertionError):
            Taxi.generate(**layout)

    with pytest.raises(AssertionError):
        Taxi.from_size(height=3, width=3, goal=(2, 2), passengers=((0, 0),), goal_rewards=(0, 1))

    with pytest.raises(AssertionError):
        Taxi.generate(goal_rewards=(0, 1))


def test_simple_chain():
    env = SimpleChain(n_states=5, goal_states=[2], prob=.8, goal_reward=1, gamma=.9)

    assert env.info.observation_space.n == 5
    assert env.info.action_space.n == 2
    assert (env.p.sum(axis=2) == 1.).all()
    assert env.p[0, 1, 0] == 1.
    assert env.p[4, 0, 4] == 1.
    assert env.r[1, 0, 2] == 1.
    assert env.r[2, 0, 2] == 0.

    env = Environment.make('SimpleChain')
    reference = SimpleChain(n_states=5, goal_states=[2], prob=.8, goal_reward=1.)

    assert np.array_equal(env.p, reference.p)
    assert np.array_equal(env.r, reference.r)
    assert env.info.observation_space.n == 5 and env.info.action_space.n == 2

    chain = SimpleChain(n_states=120, goal_states=(119,))
    finite_mdp = FiniteMDP(np.full((120, 2, 120), 1 / 120), np.zeros((120, 2, 120)), horizon=10)

    assert chain._n_rows == 2 and chain._n_columns == 96
    assert chain._viewer.size == (1920, 100)

    assert finite_mdp._n_rows == 8 and finite_mdp._n_columns == 15
    assert finite_mdp._viewer.size == (600, 320)

    short = SimpleChain(5, [2], .8, 1)
    long = SimpleChain(600, [42, 300], .8, 1)

    assert short._n_rows == 1 and short._n_columns == 5
    assert short._viewer.size == (500, 100)
    assert short._cell_of(4) == (0, 4)

    assert long._n_rows == 7 and long._n_columns == 96
    assert long._viewer.size == (1920, 140)
    assert long._cell_of(0) == (0, 0)
    assert long._cell_of(72) == (0, 72)
    assert long._cell_of(599) == (6, 23)
