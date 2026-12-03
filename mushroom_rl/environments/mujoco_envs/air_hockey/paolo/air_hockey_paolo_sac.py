"""
Trains SAC on AirHockeyPaolo (port of Paolo Magliano's planar air hockey task) with his SAC settings, and logs the
paper's metrics (J, success rate, episodic cost, ...) to a CSV file, one row per epoch.

"""
import csv
import os
import time

import numpy as np
import torch

from mushroom_rl.core import Core
from mushroom_rl.environments.mujoco_envs.air_hockey.paolo.air_hockey_paolo import AirHockeyPaolo
from mushroom_rl.environments.mujoco_envs.air_hockey.paolo.sac_setup import build_sac
from mushroom_rl.environments.mujoco_envs.air_hockey.paolo.metrics import evaluate


def experiment(seed=0, smoke=True, out_dir=None):
    # smoke=True: 2-epoch check. smoke=False: Paolo's full run (200 epochs x 10000 steps, 25 test episodes).
    n_epochs, n_steps, n_episodes_test = (2, 2500, 2) if smoke else (200, 10000, 25)
    out_dir = out_dir or os.path.join("sac_results", f"seed_{seed}" + ("_smoke" if smoke else ""))

    os.makedirs(out_dir, exist_ok=True)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    mdp = AirHockeyPaolo()
    agent = build_sac(mdp)
    core = Core(agent, mdp)

    best_J, writer, t0 = -np.inf, None, time.time()
    csv_path = os.path.join(out_dir, "metrics.csv")

    with open(csv_path, "w", newline="") as f:
        for epoch in range(n_epochs + 1):
            data = evaluate(core, n_episodes_test)
            data = dict(epoch=epoch, steps=epoch * n_steps, minutes=(time.time() - t0) / 60, **data)

            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(data.keys()))
                writer.writeheader()
            writer.writerow(data)
            f.flush()
            print(f"[seed {seed}] epoch {epoch:3d}  J {data['J']:8.3f}  success {data['success_rate']:.2f}  "
                  f"cost {data['sum_cost']:7.2f}  {data['minutes']:.1f} min", flush=True)

            if data["J"] > best_J:
                best_J = data["J"]
                agent.save(os.path.join(out_dir, "agent_best_J.msh"), full_save=True)
            if epoch % 20 == 0:
                agent.save(os.path.join(out_dir, f"agent_{epoch}.msh"), full_save=True)

            if epoch < n_epochs:
                core.learn(n_steps=n_steps, n_steps_per_fit=1, quiet=True)

def run_all(n_seeds=10, smoke=True):
    from multiprocessing import Pool
    with Pool(n_seeds) as pool:
        pool.starmap(experiment, [(seed, smoke) for seed in range(n_seeds)])


if __name__ == '__main__':
    run_all(n_seeds=10, smoke=False)
