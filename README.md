# Autonomous RC car steering with LiDAR

A small neural network steers a simulated RC car through hairpins and around obstacles using **13 LiDAR distances**. The policy learns with Proximal Policy Optimization (PPO) implemented in NumPy. The simulator sets a constant speed for each episode.

## Watch a lap

Download the repository and open [runs/demo/replay.html](runs/demo/replay.html) in a browser. It plays offline with pause and restart controls. The blue car starts on the top straight. The cyan rays show its latest range readings, and the orange circles mark obstacles.

## Reproduce the results

Run the following from the repository root with Python 3.11. The saved policy is included, so evaluation can run immediately after installing NumPy.

```sh
python -m pip install -r requirements.txt
python train.py evaluate --run runs/demo
python train.py replay --run runs/demo
```

The evaluation uses 32 held-out episodes on variations of a single circuit. Each controller sees the same seeded conditions. An episode ends on lap completion, collision or a 1,900-step timeout.

| Steering controller | Laps completed | Collisions | Mean lap progress |
| --- | ---: | ---: | ---: |
| Straight steering | 0 / 32 | 32 | 3.5% |
| PPO policy | **30 / 32** | **2** | **95.2%** |

The test seed is `200042`. Model selection uses a separate validation seed, `100042`. The replay shows one lap from the marked line. The evaluation varies starting positions, headings, road width, obstacles, speed, steering response and range noise.

## How steering works

1. [The simulator](sim.py) casts rays from −90° to +90° in 15° increments. Each ray reports the first wall or obstacle, capped at 1.5 m.
2. [The policy](policy.py) normalizes the distances and passes them through 32 hidden units. Its 481 parameters map the scan to a steering command between −1 (left) and +1 (right).
3. [The trainer](train.py) rewards forward progress and lap completion and penalizes collisions. The policy receives only the ranges. The simulator uses the circuit geometry to calculate progress and detect collisions.

## Train a new policy

```sh
python train.py train --updates 2 --run runs/smoke
python train.py train --hours 8 --run runs/ppo
python train.py evaluate --run runs/ppo
```

The two-update run checks the training pipeline. The longer run saves a checkpoint after each update and exports the best validation policy. Repeat the training command with the same run directory to resume. The checkpoint restores the network, optimizer and random generator state. Simulation episodes restart.

Edit [layout.json](layout.json) to move obstacles. Each entry is `[x, y, radius]` in pixels with the origin at the top left. The circuit assumes 100 pixels per meter. Use a fresh run directory when changing the layout, seed or number of environments.

## Scope

The results measure simulated steering on one circuit. Performance on a new circuit, Raspberry Pi inference latency and physical vehicle behavior remain unverified. The project includes an offline inference interface and no motor controller.

Algorithm reference — [Schulman et al., Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
