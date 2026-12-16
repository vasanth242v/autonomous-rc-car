"""Raster LiDAR and car dynamics on the circuit traced from the supplied image."""
import json

import numpy as np

from policy import ANGLES_DEG, MAX_RANGE_M, features

SIZE = (1118, 758)
CELL = 4
RAY_ANGLES = np.deg2rad(ANGLES_DEG)
SAMPLES = np.arange(4, MAX_RANGE_M * 100 + 3, 4)
HALF_WIDTH = 43
HORIZON = 1900


def load_layout(path):
    raw = json.loads(path.read_bytes())['obstacles']
    obstacles = np.asarray(raw, dtype=float) if raw else np.empty((0, 3))
    if obstacles.ndim != 2 or obstacles.shape[1] != 3 or len(obstacles) > 16:
        raise ValueError('Use up to 16 [x, y, radius] obstacle triples')
    if not np.isfinite(obstacles).all() or np.any(obstacles[:, 2] <= 0):
        raise ValueError('Obstacle values must be finite and radii positive')
    return obstacles


def centerline():
    """The route starts on the top straight and travels to the right."""
    points = [np.array([540, 71])]

    def straight(x, y):
        start, end = points[-1], np.array([x, y])
        count = int(np.ceil(np.linalg.norm(end - start) / 6))
        points.extend(np.linspace(start, end, count + 1)[1:])

    def arc(x, y, radius, start, end):
        count = int(np.ceil(np.deg2rad(abs(end - start)) * radius / 6))
        angle = np.deg2rad(np.linspace(start, end, count + 1)[1:])
        points.extend(np.column_stack((x + radius * np.cos(angle), y + radius * np.sin(angle))))

    straight(982, 71)
    arc(982, 131, 60, -90, 90)
    straight(500, 191)
    arc(500, 251, 60, -90, -270)
    straight(620, 311)
    arc(620, 371, 60, -90, 0)
    arc(860, 371, 180, 180, 90)
    arc(860, 491, 60, 90, -90)
    arc(860, 371, 60, 90, 270)
    arc(860, 491, 180, -90, 90)
    straight(500, 671)
    arc(500, 611, 60, 90, 270)
    arc(500, 491, 60, 90, -90)
    arc(500, 251, 180, 90, 180)
    arc(260, 251, 60, 0, -180)
    straight(200, 491)
    arc(260, 491, 60, 180, 90)
    arc(260, 611, 60, -90, 90)
    arc(260, 491, 180, 90, 180)
    straight(80, 251)
    arc(260, 251, 180, 180, 270)
    straight(540, 71)
    return np.array(points[:-1])


class Track:
    def __init__(self):
        self.points = centerline()
        count = len(self.points)
        steps = np.roll(self.points, -1, axis=0) - self.points
        lengths = np.linalg.norm(steps, axis=1)
        self.along = np.r_[0, np.cumsum(lengths[:-1])]
        self.length = lengths.sum()
        self.heading = np.arctan2(steps[:, 1], steps[:, 0])
        gx, gy = np.meshgrid(np.arange(0, SIZE[0], CELL), np.arange(0, SIZE[1], CELL))
        grid = np.column_stack((gx.ravel(), gy.ravel()))
        nearest = np.empty(len(grid), dtype=int)
        distance = np.empty(len(grid), dtype=np.float32)
        # Dense centerline samples approximate a continuous wall on this grid.
        for first in range(0, len(grid), 512):
            block = slice(first, first + 512)
            offset = grid[block, None, :] - self.points
            squared = np.sum(offset ** 2, axis=2)
            index = np.argmin(squared, axis=1)
            nearest[block] = index
            distance[block] = np.sqrt(squared[np.arange(len(index)), index])
        self.index = nearest.reshape(gx.shape)
        self.distance = distance.reshape(gx.shape)
        self.ahead = np.searchsorted(np.r_[self.along, self.length],
                                    (self.along + 40) % self.length) % count

    def cell(self, point):
        x = np.clip(np.rint(point[..., 0] / CELL).astype(int), 0, self.index.shape[1] - 1)
        y = np.clip(np.rint(point[..., 1] / CELL).astype(int), 0, self.index.shape[0] - 1)
        return y, x


class Simulator:
    def __init__(self, track, count, obstacles, rng):
        self.track = track
        self.n = count
        self.layout = obstacles
        self.rng = rng
        self.p = np.zeros((count, 2))
        self.width = np.zeros(count)
        self.obstacles = np.zeros((count, *obstacles.shape))
        self.heading = np.zeros(count)
        self.position = np.zeros(count)
        self.steer = np.zeros(count)
        self.speed = np.zeros(count)
        self.grip = np.zeros(count)
        self.progress = np.zeros(count)
        self.age = np.zeros(count, dtype=int)
        self.reset(np.ones(count, dtype=bool))

    def reset(self, mask):
        n, rng = int(mask.sum()), self.rng
        if not n:
            return
        self.width[mask] = HALF_WIDTH + rng.uniform(-4, 4, n)
        course = np.broadcast_to(self.layout, (n, *self.layout.shape)).copy()
        course[:, :, :2] += rng.uniform(-10, 10, course[:, :, :2].shape)
        course[:, :, 2] *= rng.uniform(0.9, 1.12, course[:, :, 2].shape)
        self.obstacles[mask] = course
        indices = rng.integers(len(self.track.points), size=(n, 32))
        spawns = self.track.points[indices]
        offsets = spawns[:, :, None, :] - course[:, None, :, :2]
        clear = (np.linalg.norm(offsets, axis=-1) > course[:, None, :, 2] + 28).all(axis=2)
        if not clear.any(axis=1).all():
            raise ValueError('Could not spawn a car. Leave open space on the track.')
        index = indices[np.arange(n), np.argmax(clear, axis=1)]
        self.p[mask] = self.track.points[index]
        self.heading[mask] = self.track.heading[index] + rng.uniform(-0.08, 0.08, n)
        self.position[mask] = self.track.along[index]
        self.steer[mask] = self.progress[mask] = self.age[mask] = 0
        self.speed[mask] = rng.uniform(2.9, 3.5, n)
        self.grip[mask] = rng.uniform(0.09, 0.11, n)

    def ranges(self):
        angles = self.heading[:, None] + RAY_ANGLES
        rays = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
        samples = self.p[:, None, None, :] + rays[:, :, None, :] * SAMPLES[None, None, :, None]
        wall = self.track.distance[self.track.cell(samples)] >= self.width[:, None, None]
        first = np.argmax(wall, axis=2)
        distance = np.where(wall.any(axis=2), SAMPLES[first], MAX_RANGE_M * 100)
        for obstacle in self.obstacles.transpose(1, 0, 2):
            offset = self.p - obstacle[:, :2]
            b = np.sum(rays * offset[:, None, :], axis=2)
            c = np.sum(offset ** 2, axis=1) - obstacle[:, 2] ** 2
            disc = b ** 2 - c[:, None]
            near = -b - np.sqrt(np.maximum(disc, 0))
            hits = (disc >= 0) & (near >= 0)
            distance = np.minimum(distance, np.where(hits, near, np.inf))
        noisy = distance * 0.01 + self.rng.normal(0, 0.008, distance.shape)
        return np.clip(noisy, 0, MAX_RANGE_M).astype(np.float32)

    def observe(self):
        return features(self.ranges())

    def step(self, action):
        self.steer += 0.42 * (action - self.steer)
        self.heading += self.steer * self.grip
        heading = np.stack((np.cos(self.heading), np.sin(self.heading)), axis=1)
        self.p += heading * self.speed[:, None]
        cells = self.track.cell(self.p)
        position = self.track.along[self.track.index[cells]]
        length = self.track.length
        delta = (position - self.position + length / 2) % length - length / 2
        self.position = position
        self.age += 1

        # Approximate the footprint by three overlapping circles along the chassis.
        body = self.p[:, None, :] + heading[:, None, :] * np.array([-7, 0, 7])[None, :, None]
        outside = (self.track.distance[self.track.cell(body)] >= self.width[:, None] - 7).any(1)
        offset = body[:, :, None, :] - self.obstacles[:, None, :, :2]
        hit = (np.sum(offset ** 2, axis=-1) <= (self.obstacles[:, None, :, 2] + 7) ** 2)
        crash = outside | hit.any(axis=(1, 2))
        self.progress += np.where(crash, 0, np.clip(delta, -12, 12))
        lap = (self.progress >= length) & ~crash
        done = lap | crash | (self.age >= HORIZON)
        reward = 0.07 * np.clip(delta, -12, 12) - 3 * crash + 2 * lap
        return reward.astype(np.float32), done, crash, lap
