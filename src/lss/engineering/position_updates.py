"""Bounded updates for maximizing a scalar network score at fixed sites."""
import numpy as np


class PositionUpdate:
    def __init__(self, initial_gradient, free, percent, method, cap):
        if percent not in (50, 100) or cap <= 0 or method not in ('global', 'unit', 'adam'):
            raise ValueError("Invalid position update")
        self.method, self.cap = method, cap
        rank = np.argsort(-np.linalg.norm(initial_gradient[free], axis=1), kind='stable')
        self.sites = free[rank[:(len(free) * percent + 99) // 100]]
        self.m = np.zeros_like(initial_gradient[self.sites])
        self.v = np.zeros_like(self.m)
        self.t = 0

    def step(self, gradient):
        self.t += 1
        g = gradient[self.sites]
        lengths = np.linalg.norm(g, axis=1, keepdims=True)
        if self.method == 'global':
            denom = lengths.max()
        elif self.method == 'unit':
            denom = lengths
        else:
            self.m = .9 * self.m + .1 * g
            self.v = .999 * self.v + .001 * np.square(g)
            g = (self.m / (1 - .9**self.t)) / (np.sqrt(self.v / (1 - .999**self.t)) + 1e-8)
            denom = np.maximum(1., np.linalg.norm(g, axis=1, keepdims=True))
        move = np.zeros_like(gradient)
        move[self.sites] = self.cap * np.divide(g, denom, out=np.zeros_like(g), where=denom > 0)
        return move
