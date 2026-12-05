import numpy as np


def evaluate(core, n_episodes_test):
    dataset = core.evaluate(n_episodes=n_episodes_test, quiet=True)
    info = dataset.info
    lengths = np.asarray(dataset.episodes_length)

    data = dict(J=float(np.mean(dataset.discounted_return)),
                R=float(np.mean(dataset.undiscounted_return)),
                episode_length=float(np.mean(lengths)))
    
    data['entropy'] = core.agent.policy.entropy(core.agent.history_manager.parse_state(dataset)).item()

    # Every key containing 'cost' is summarised per episode, as in Paolo's evaluate()
    for k, v in info.items():
        if 'cost' not in k:
            continue
        v = np.asarray(v)
        start, rate, total, mean, worst = 0, [], [], [], []
        for n in lengths:
            c = np.maximum(v[start:start + n], 0)
            if c.ndim >= 2:
                c = c.max(axis=1)           # worst constraint at each step
            rate.append(np.sum(c > 0) / n)  # fraction of steps with a violation
            total.append(np.sum(c))         # episodic cost (the paper's safety metric)
            mean.append(np.mean(c))
            worst.append(np.max(c))
            start += n
        name = k.removesuffix('cost')
        data[f'{name}violation_rate'] = np.mean(rate)
        data[f'{name}sum_cost'] = np.mean(total)
        data[f'{name}mean_cost'] = np.mean(mean)
        data[f'{name}max_cost'] = np.mean(worst)

    data['success_rate'] = float(np.sum(info['success']) / len(lengths))
    data['joint_vel'] = float(np.mean(info['joint_vel']))
    # PORT: fraction of evaluation episodes ended by the puck guard (not in Paolo's code)
    data['puck_unstable_rate'] = float(np.sum(info['puck_unstable']) / len(lengths))

    # Puck velocity when it crosses the middle of the table (the paper's metric), value at the last step of each episode
    last = np.cumsum(lengths) - 1
    data['puck_vel_cross'] = float(np.mean(np.asarray(info['puck_vel_cross'])[last]))
    return data
