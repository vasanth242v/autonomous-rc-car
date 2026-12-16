"""Headless PPO training and evaluation, with no framework beyond NumPy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import time

import numpy as np

from policy import FORMAT, HIDDEN, PARAMS, network, unpack
from sim import HORIZON, Simulator, Track, load_layout

STD = 0.40
STEPS = 128
VALIDATION = 100_042
TEST = 200_042
STOP = False


def stop(_signal, _frame):
    global STOP
    STOP = True


def gradient(weights, obs, hidden, dout):
    _, _, output = unpack(weights)
    dh = dout[:, None] * output * (1 - hidden ** 2)
    return np.concatenate(((obs.T @ dh).ravel(), dh.sum(axis=0),
                           hidden.T @ dout, [dout.sum()]))


def collect(sim, obs, actor, critic, rng):
    inputs, actions, means, values, rewards, live = [], [], [], [], [], []
    for _ in range(STEPS):
        mean = network(actor, obs)[0]
        raw = mean + rng.standard_normal(sim.n, dtype=np.float32) * STD
        reward, done, _, _ = sim.step(np.tanh(raw))
        inputs.append(obs)
        actions.append(raw)
        means.append(mean)
        values.append(network(critic, obs)[0])
        rewards.append(reward)
        live.append(~done)
        sim.reset(done)
        obs = sim.observe()
    future = network(critic, obs)[0]
    gae = np.zeros_like(future)
    advantages = np.empty_like(values)
    for t in reversed(range(STEPS)):
        delta = rewards[t] + 0.99 * live[t] * future - values[t]
        gae = delta + 0.99 * 0.95 * live[t] * gae
        advantages[t] = gae
        future = values[t]
    returns = advantages + values
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    batch = (np.concatenate(inputs), np.ravel(actions), np.ravel(means),
             advantages.ravel(), returns.ravel())
    return obs, batch


def optimize(weights, momentum, squared, iteration, batch, rng):
    obs, raw, old_mean, adv, returns = batch
    for _ in range(4):
        order = rng.permutation(len(raw))
        for start in range(0, len(order), 256):
            i = order[start:start + 256]
            x = obs[i]
            mean, hidden = network(weights[0], x)
            value, value_hidden = network(weights[1], x)
            # The tanh Jacobian cancels in the new/old probability ratio.
            log_ratio = ((raw[i] - old_mean[i]) ** 2 - (raw[i] - mean) ** 2) / (2 * STD ** 2)
            ratio = np.exp(np.clip(log_ratio, -20, 20))
            clipped = ((adv[i] > 0) & (ratio > 1.2)) | ((adv[i] < 0) & (ratio < 0.8))
            dmean = np.where(clipped, 0, -adv[i] * ratio * (raw[i] - mean) / STD ** 2)
            grads = np.stack((gradient(weights[0], x, hidden, dmean / len(i)),
                              gradient(weights[1], x, value_hidden, (value - returns[i]) / len(i))))
            grads *= min(1, 0.5 / (np.linalg.norm(grads) + 1e-8))
            iteration += 1
            momentum[:] = 0.9 * momentum + 0.1 * grads
            squared[:] = 0.999 * squared + 0.001 * grads ** 2
            first = momentum / (1 - 0.9 ** iteration)
            second = squared / (1 - 0.999 ** iteration)
            weights -= 0.0003 * first / (np.sqrt(second) + 1e-8)
    return iteration


def evaluate(actor, track, obstacles, seed, episodes=32):
    sim = Simulator(track, episodes, obstacles, np.random.default_rng(seed))
    live = np.ones(episodes, dtype=bool)
    laps = np.zeros(episodes)
    collisions = completions = 0
    for _ in range(HORIZON):
        action = np.tanh(network(actor, sim.observe())[0])
        _, done, crash, lap = sim.step(action)
        laps[live] = sim.progress[live] / track.length
        collisions += int((live & crash).sum())
        completions += int((live & lap).sum())
        live &= ~done
        if not live.any():
            break
    return completions, collisions, float(laps.mean()), float(laps.min())


def report(label, result):
    complete, crashes, average, worst = result
    print(f'{label}: {complete}/32 complete, {crashes}/32 crash, '
          f'mean {average:.3f}, worst {worst:.3f} laps', flush=True)


def save(path, **arrays):
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as handle:
        np.savez(handle, **arrays)
    os.replace(temp, path)


def export(run, actor):
    save(run / 'policy.npz', format=FORMAT, actor=actor)


def train(args, track, obstacles, signature):
    args.run.mkdir(parents=True, exist_ok=True)
    path = args.run / 'checkpoint.npz'
    rng = np.random.default_rng(args.seed)
    weights = rng.normal(0, 0.12, (2, PARAMS)).astype(np.float32)
    momentum, squared = np.zeros_like(weights), np.zeros_like(weights)
    best_actor = weights[0].copy()
    update = iteration = 0
    best = (-1, 0, 0)
    if path.exists():
        with np.load(path, allow_pickle=False) as state:
            if str(state['signature']) != signature:
                raise SystemExit('Layout, seed, or environment count changed. Use a new --run folder.')
            weights, momentum, squared = (state[k] for k in ('weights', 'momentum', 'squared'))
            update, iteration = int(state['update']), int(state['iteration'])
            best, best_actor = tuple(state['best']), state['best_actor']
            rng.bit_generator.state = json.loads(str(state['rng']))
        export(args.run, best_actor)
        print(f'Resumed after update {update}', flush=True)

    sim = Simulator(track, args.envs, obstacles, rng)
    obs = sim.observe()
    deadline = time.monotonic() + args.hours * 3600
    target = update + args.updates if args.updates else float('inf')
    while not STOP and update < target and time.monotonic() < deadline:
        obs, batch = collect(sim, obs, *weights, rng)
        iteration = optimize(weights, momentum, squared, iteration, batch, rng)
        update += 1
        improved = False
        if update == 1 or update % 10 == 0 or update == target or STOP or time.monotonic() >= deadline:
            result = evaluate(weights[0], track, obstacles, VALIDATION)
            report(f'update {update} validation', result)
            score = (result[0], -result[1], result[2])
            if score > best:
                best, best_actor = score, weights[0].copy()
                improved = True
        save(path, signature=signature, weights=weights, momentum=momentum, squared=squared,
             update=update, iteration=iteration, best=best, best_actor=best_actor,
             rng=json.dumps(rng.bit_generator.state))
        if improved:
            export(args.run, best_actor)
    print(f'Finished after update {update}. Best validation policy: {args.run / "policy.npz"}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('train', 'evaluate', 'replay'))
    parser.add_argument('--layout', type=Path, default=Path('layout.json'))
    parser.add_argument('--run', type=Path, default=Path('runs/ppo'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--envs', type=int, default=32)
    parser.add_argument('--hours', type=float, default=8)
    parser.add_argument('--updates', type=int, default=0, help='additional updates, 0 for time limit only')
    args = parser.parse_args()
    if not 0 <= args.seed < 10_000 or args.envs < 1 or args.updates < 0:
        parser.error('Seed must be 0-9999, envs positive, updates non-negative')
    if not np.isfinite(args.hours) or args.hours <= 0:
        parser.error('Hours must be positive and finite')
    obstacles = load_layout(args.layout)
    track = Track()
    if args.mode == 'train':
        conditions = f'{FORMAT}:{args.seed}:{args.envs}:{HORIZON}'.encode() + track.points.tobytes()
        signature = hashlib.sha256(conditions + obstacles.tobytes()).hexdigest()
        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        train(args, track, obstacles, signature)
    else:
        from policy import SteeringPolicy

        actor = SteeringPolicy(args.run / 'policy.npz').weights
        if args.mode == 'evaluate':
            report('Straight steering baseline', evaluate(np.zeros_like(actor), track, obstacles, TEST))
            report('PPO held-out test', evaluate(actor, track, obstacles, TEST))
        else:
            from replay import replay

            replay(actor, track, obstacles, TEST, args.run / 'replay.html')


if __name__ == '__main__':
    main()
