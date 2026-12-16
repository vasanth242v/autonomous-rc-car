"""NumPy steering inference for recorded LiDAR scans on the Raspberry Pi."""
import sys

import numpy as np

ANGLES_DEG = np.arange(-90, 91, 15)
MAX_RANGE_M = 1.5
HIDDEN = 32
INPUTS = len(ANGLES_DEG)
PARAMS = (INPUTS + 2) * HIDDEN + 1
FORMAT = 1


def features(ranges):
    return np.minimum(ranges / MAX_RANGE_M, 1) * 2 - 1


class SteeringPolicy:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as model:
            if int(model['format']) != FORMAT:
                raise ValueError('Unsupported policy file version')
            self.weights = model['actor'].astype(np.float32)
        if self.weights.shape != (PARAMS,):
            raise ValueError('Unexpected policy shape')
        if not np.isfinite(self.weights).all():
            raise ValueError('Invalid model weights')

    def steer(self, ranges_m):
        """Return -1 (left) to +1 (right). An invalid scan raises ValueError."""
        ranges = np.asarray(ranges_m, dtype=np.float32)
        if ranges.shape != ANGLES_DEG.shape:
            raise ValueError(f'Expected {len(ANGLES_DEG)} LiDAR ranges')
        if not np.isfinite(ranges).all() or (ranges < 0).any():
            raise ValueError('Expected finite, non-negative ranges in metres')
        return float(np.tanh(network(self.weights, features(ranges))[0]))


def network(weights, obs):
    inputs, bias, output = unpack(weights)
    hidden = np.tanh(obs @ inputs + bias)
    out = hidden @ output + weights[-1]
    return out, hidden


def unpack(weights):
    inputs = weights[: INPUTS * HIDDEN].reshape(INPUTS, HIDDEN)
    return inputs, weights[INPUTS * HIDDEN : -HIDDEN - 1], weights[-HIDDEN - 1 : -1]


if __name__ == '__main__':
    if len(sys.argv) != len(ANGLES_DEG) + 2:
        sys.exit('Usage: python policy.py policy.npz <13 distances in metres>')
    print(SteeringPolicy(sys.argv[1]).steer([float(value) for value in sys.argv[2:]]))
