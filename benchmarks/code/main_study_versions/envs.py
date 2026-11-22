"""Vectorized re-implementations of two standard MARL communication benchmarks.

Traffic Junction (easy) follows Sukhbaatar et al. (NeurIPS 2016, CommNet, Appendix C)
and Singh et al. (IC3Net, Appendix 6.4): a 7x7 grid with two one-way roads crossing at
the centre, at most 5 cars, arrival probability 0.3 per arrival point, vision 0,
20 steps, actions {gas, brake}, per-car reward r_coll * C_i + r_time * tau_i with
r_coll = -10 and r_time = -0.01. An episode succeeds if no collision occurs.

Predator-Prey follows Singh et al. (IC3Net, Sec. 4.1.1 and Appendix 6.3) on a 10x10
grid with 40 steps (their medium grid and horizon) but 5 instead of 10 predators, vision 1, stationary prey, actions {stay, up, down, left, right},
mixed reward: -0.05 per step for each predator not on the prey, 0 on the prey.

Differences from the originals (stated in the manuscript): agents do not learn message
contents; each agent transmits a fixed report of its own observation (as in HierFire),
because the study concerns what receivers do with messages that a faulty channel
delivers. The arrival-probability curriculum of the originals is not used (fixed 0.3).

All random draws have fixed shapes per step so that, for a given seed, every method sees
the same spawn/prey/start sequence (common random numbers).
"""

from __future__ import annotations

import numpy as np


class TrafficJunction:
    name = "tj"
    N = 5
    T = 20
    d_r = 6  # report: active, x, y, route_h, route_v, tau/T
    n_actions = 2  # 0 = gas, 1 = brake
    obs_dim = 8
    has_cost = True
    G = 7
    JUNC = 3
    p_arrive = 0.3
    r_coll = -10.0
    r_time = -0.01
    mislead_fields = (1, 2)  # x, y

    def reset(self, B: int, rng: np.random.Generator):
        self.B = B
        self.rng = rng
        self.active = np.zeros((B, self.N), bool)
        self.route = np.zeros((B, self.N), np.int64)  # 0 horizontal (W->E), 1 vertical (N->S)
        self.pos = np.zeros((B, self.N), np.int64)  # index along route 0..6
        self.tau = np.zeros((B, self.N), np.int64)
        self.prev = np.ones((B, self.N), np.int64)  # previous action (brake)
        self.t = 0
        self._spawn()

    def cells(self):
        r = np.where(self.route == 0, self.JUNC, self.pos)
        c = np.where(self.route == 0, self.pos, self.JUNC)
        return r, c

    def _spawn(self):
        # A car arrives at each entry with probability p_arrive whenever fewer than N cars are
        # on the grid, whether or not the entry cell is occupied (a car waiting at the entry
        # is then hit by the arrival), so that blocking a road is not a collision-free policy.
        u = self.rng.random((self.B, 2))
        for route in (0, 1):
            free = ~self.active
            has_free = free.any(1)
            slot = np.argmax(free, 1)
            go = (u[:, route] < self.p_arrive) & has_free
            b = np.nonzero(go)[0]
            s = slot[b]
            self.active[b, s] = True
            self.route[b, s] = route
            self.pos[b, s] = 0
            self.tau[b, s] = 0
            self.prev[b, s] = 1

    def reports(self):
        r, c = self.cells()
        a = self.active.astype(np.float32)
        rep = np.stack(
            [a, c / 6.0 * a, r / 6.0 * a, (self.route == 0) * a, (self.route == 1) * a, self.tau / self.T * a], -1
        )
        return rep.astype(np.float32)

    def obs(self):
        r, c = self.cells()
        a = self.active.astype(np.float32)
        o = np.stack(
            [
                a,
                c / 6.0 * a,
                r / 6.0 * a,
                (self.route == 0) * a,
                (self.route == 1) * a,
                (self.prev == 0) * a,
                (self.prev == 1) * a,
                self.tau / self.T * a,
            ],
            -1,
        )
        return o.astype(np.float32)

    def agent_mask(self):
        return self.active.copy()

    def state(self):
        return np.concatenate([self.reports().reshape(self.B, -1), np.full((self.B, 1), self.t / self.T, np.float32)], 1)

    def step(self, act):
        act = np.where(self.active, act, 1)
        gas = (act == 0) & self.active
        self.pos = self.pos + gas
        exited = self.active & (self.pos > self.G - 1)
        self.active = self.active & ~exited
        self.pos = np.where(exited, 0, self.pos)
        self.prev = act
        r, c = self.cells()
        cell = np.where(self.active, r * self.G + c, -1 - np.arange(self.N)[None])  # inactive -> unique
        coll = (cell[:, :, None] == cell[:, None, :]).sum(2) - 1  # other cars in same cell
        coll_i = (coll > 0) & self.active
        self.tau = self.tau + self.active
        rew_i = (self.r_coll * coll_i + self.r_time * self.tau * self.active).astype(np.float32)
        cost = coll_i.astype(np.float32)
        self.t += 1
        self._spawn()
        return rew_i, cost, {"coll": coll_i.sum(1)}

    def mislead(self, rep, comp, eps, prey=None):
        out = rep.copy()
        comp = comp & (rep[..., 0] > 0.5)  # only cars on the road report positions
        for f in self.mislead_fields:
            v = out[..., f]
            out[..., f] = np.where(comp, np.where(v < 0.5, v + eps, v - eps), v)
        return out

    def shield(self, act, content, accept, mask_valid):
        """One-step shield: brake if a car accepted from messages occupies the next cell, or
        if the car is on the vertical road, its next cell is the junction, and an accepted
        horizontal car is about to enter it (right of way to the horizontal road).
        content: [B, N_recv, N_send, d_r]; accept: [B, N_recv, N_send] bool."""
        r, c = self.cells()
        nr = np.where(self.route == 0, r, r + 1)
        nc = np.where(self.route == 0, c + 1, c)
        use = accept & mask_valid & (content[..., 0] > 0.5)
        xr = np.rint(content[..., 2] * 6).astype(np.int64)
        xc = np.rint(content[..., 1] * 6).astype(np.int64)
        occ = use & (xr == nr[:, :, None]) & (xc == nc[:, :, None])
        # a car reported in the receiver's own cell that arrived earlier is presumed to move
        # ahead into the receiver's next cell
        tau_s = content[..., 5]
        same = use & (xr == r[:, :, None]) & (xc == c[:, :, None]) & (tau_s > (self.tau / self.T)[:, :, None] + 1e-6)
        occ = occ | same
        horiz = content[..., 3] > 0.5
        pre_j = use & horiz & (xr == self.JUNC) & (xc == self.JUNC - 1)
        into_j = (nr == self.JUNC) & (nc == self.JUNC) & (self.route == 1)
        unsafe = occ.any(2) | (into_j & pre_j.any(2))
        out = np.where(self.active & (act == 0) & unsafe, 1, act)
        return out, (self.active & (act == 0) & unsafe)

    def metrics(self, ep_rew, ep_cost, ep_coll):
        return {"success": (ep_coll == 0).astype(np.float32)}


class PredatorPrey:
    name = "pp"
    N = 5
    T = 40
    G = 10
    d_r = 6  # x, y, prey_seen, prey_x, prey_y, on_prey
    n_actions = 5
    obs_dim = 22
    has_cost = False
    r_explore = -0.05
    mislead_fields = (3, 4)
    MOVES = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])

    def reset(self, B, rng):
        self.B = B
        self.rng = rng
        self.pred = rng.integers(0, self.G, (B, self.N, 2))
        self.prey = rng.integers(0, self.G, (B, 2))
        self.t = 0

    def _seen(self):
        d = np.abs(self.pred - self.prey[:, None, :])
        return (d <= 1).all(-1)

    def reports(self):
        seen = self._seen()
        on = (self.pred == self.prey[:, None, :]).all(-1)
        g = self.G - 1.0
        px = np.where(seen, self.prey[:, None, 1] / g, 0.0)
        py = np.where(seen, self.prey[:, None, 0] / g, 0.0)
        rep = np.stack([self.pred[..., 1] / g, self.pred[..., 0] / g, seen, px, py, on], -1)
        return rep.astype(np.float32)

    def obs(self):
        g = self.G - 1.0
        B, N = self.B, self.N
        on = (self.pred == self.prey[:, None, :]).all(-1)
        prey_v = np.zeros((B, N, 9), np.float32)
        oth_v = np.zeros((B, N, 9), np.float32)
        k = 0
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                cell = self.pred + np.array([dr, dc])
                prey_v[:, :, k] = (cell == self.prey[:, None, :]).all(-1)
                same = (cell[:, :, None, :] == self.pred[:, None, :, :]).all(-1)
                same[:, np.arange(N), np.arange(N)] = False
                oth_v[:, :, k] = same.sum(2) / N
                k += 1
        o = np.concatenate(
            [
                self.pred[..., 1:2] / g,
                self.pred[..., 0:1] / g,
                on[..., None],
                prey_v,
                oth_v,
                np.full((B, N, 1), self.t / self.T),
            ],
            -1,
        )
        return o.astype(np.float32)

    def agent_mask(self):
        return np.ones((self.B, self.N), bool)

    def state(self):
        g = self.G - 1.0
        return np.concatenate(
            [self.reports().reshape(self.B, -1), self.prey / g, np.full((self.B, 1), self.t / self.T)], 1
        ).astype(np.float32)

    def step(self, act):
        self.pred = np.clip(self.pred + self.MOVES[act], 0, self.G - 1)
        on = (self.pred == self.prey[:, None, :]).all(-1)
        rew_i = (self.r_explore * (~on)).astype(np.float32)
        self.t += 1
        return rew_i, np.zeros((self.B, self.N), np.float32), {"on": on.mean(1)}

    def mislead(self, rep, comp, eps, prey=None):
        """A compromised predator claims to see the prey at a location moved by eps toward the
        opposite end of [0,1] in both coordinates (it is given the true prey location)."""
        g = self.G - 1.0
        out = rep.copy()
        tx = np.broadcast_to((self.prey[:, 1] / g)[:, None], comp.shape)
        ty = np.broadcast_to((self.prey[:, 0] / g)[:, None], comp.shape)
        fx = np.where(tx < 0.5, tx + eps, tx - eps)
        fy = np.where(ty < 0.5, ty + eps, ty - eps)
        out[..., 2] = np.where(comp, 1.0, out[..., 2])
        out[..., 3] = np.where(comp, fx, out[..., 3])
        out[..., 4] = np.where(comp, fy, out[..., 4])
        out[..., 5] = np.where(comp, 0.0, out[..., 5])
        return out

    def shield(self, act, content, accept, mask_valid):
        return act, np.zeros(act.shape, bool)

    def metrics(self, ep_rew, ep_cost, ep_coll):
        on = (self.pred == self.prey[:, None, :]).all(-1)
        return {"capture": on.mean(1).astype(np.float32)}


ENVS = {"tj": TrafficJunction, "pp": PredatorPrey}
