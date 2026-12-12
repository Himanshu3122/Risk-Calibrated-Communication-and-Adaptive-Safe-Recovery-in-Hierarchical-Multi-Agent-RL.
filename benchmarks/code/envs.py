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

    def shield_reach(self, act, content, accept, mask_valid, acc_raw, last, age, has):
        """Reachability shield (TJ follow-up 3): the rules of shield() for accepted reports, plus,
        for every sender whose current report is not accepted, the cells its last accepted report
        could have reached since (route index p, ..., p + age; one cell per step) are treated as
        possibly occupied, and a car brakes if its next cell is among them."""
        out, trig = self.shield(act, content, accept, mask_valid)
        r, c = self.cells()
        nr = np.where(self.route == 0, r, r + 1)
        nc = np.where(self.route == 0, c + 1, c)
        unknown = has & ~acc_raw & (last[..., 0] > 0.5)
        horiz = last[..., 3] > 0.5
        p = np.where(horiz, np.rint(last[..., 1] * 6), np.rint(last[..., 2] * 6)).astype(np.int64)
        hi = p + age
        nr3, nc3 = nr[:, :, None], nc[:, :, None]
        hit_h = horiz & (nr3 == self.JUNC) & (nc3 >= p) & (nc3 <= hi)
        hit_v = ~horiz & (nc3 == self.JUNC) & (nr3 >= p) & (nr3 <= hi)
        unsafe = (unknown & (hit_h | hit_v)).any(2)
        extra = self.active & (out == 0) & unsafe
        return np.where(extra, 1, out), trig | extra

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


class LevelBasedForaging:
    """Vectorized Level-Based Foraging with the rules of the official package lbforaging 2.0.0
    (Christianos et al., NeurIPS 2020; Papoudakis et al., NeurIPS 2021 Datasets and Benchmarks),
    task Foraging-2s-10x10-4p-3f-v3: 10x10 grid, 4 agents with levels in {1, 2}, 3 food items
    with levels drawn uniformly from 1 to the sum of the three lowest agent levels, sight 2
    (5x5 view), 50 steps, no forced cooperation, no penalty, normalized reward (a fully
    foraged episode has team return 1). Dynamics, spawning and rewards are checked against
    the official package by test_lbf.py.

    Differences: the episode always runs 50 steps (after the last item is collected all
    rewards are 0, so returns are unchanged); each agent also observes its own absolute
    position and level and the time, because received reports are in absolute coordinates;
    the view uses the three layers of the official grid observation (agent level, food
    level, accessible), normalized."""

    name = "lbf"
    N = 4
    T = 50
    G = 10
    F = 3
    sight = 2
    max_lvl = 2
    d_r = 7  # x, y, level, food_seen, food_x, food_y, food_level (nearest visible item)
    n_actions = 6  # none, north, south, west, east, load
    has_cost = False
    mislead_fields = (4, 5)
    MOVES = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]])
    K_CAND = 64  # candidate cells per item (official: rejection sampling, up to 1000 attempts)

    def __init__(self):
        v = 2 * self.sight + 1
        self.obs_dim = 3 * v * v + 4
        self.extra_state_dim = 3 * self.F
        self.fmax = 3.0 * self.max_lvl  # largest possible item level

    def reset(self, B, rng):
        G, N, F = self.G, self.N, self.F
        self.B, self.rng, self.t = B, rng, 0
        cells = np.argsort(rng.random((B, G * G)), 1)[:, :N]  # distinct uniform cells
        self.pos = np.stack([cells // G, cells % G], -1)
        self.lvl = rng.integers(1, self.max_lvl + 1, (B, N))
        sum3 = np.sort(self.lvl, 1)[:, :3].sum(1)
        cand = rng.integers(1, G - 1, (B, F, self.K_CAND, 2))
        u = rng.random((B, F))
        self.fpos = np.zeros((B, F, 2), np.int64)
        self.flvl = (1 + np.floor(u * sum3[:, None])).astype(np.int64)
        self.alive = np.zeros((B, F), bool)
        for f in range(F):
            c = cand[:, f]  # [B, K, 2]
            ok = ~(c[:, :, None, :] == self.pos[:, None, :, :]).all(-1).any(2)
            for g in range(f):
                d = np.abs(c - self.fpos[:, None, g, :])
                near = (d <= 1).all(-1) | ((d[..., 0] == 0) & (d[..., 1] <= 2)) | ((d[..., 1] == 0) & (d[..., 0] <= 2))
                ok &= ~(near & self.alive[:, None, g])
            k = np.argmax(ok, 1)
            got = ok[np.arange(B), k]
            self.fpos[:, f] = c[np.arange(B), k]
            self.alive[:, f] = got
        self.flvl = np.where(self.alive, self.flvl, 0)
        self.spawned = self.flvl.sum(1).astype(np.float64)

    def _field(self):
        fld = np.zeros((self.B, self.G, self.G), np.int64)
        b, f = np.nonzero(self.alive)
        fld[b, self.fpos[b, f, 0], self.fpos[b, f, 1]] = self.flvl[b, f]
        return fld

    def _at(self, fld, rc):
        b = np.arange(self.B)[:, None]
        return fld[b, rc[..., 0], rc[..., 1]]

    def step(self, act):
        G = self.G
        fld = self._field()
        tgt = self.pos + self.MOVES[act]
        inb = ((tgt >= 0) & (tgt < G)).all(-1)
        free = self._at(fld, np.clip(tgt, 0, G - 1)) == 0
        is_move = (act >= 1) & (act <= 4)
        # official adjacent_food: four neighbours with indices clamped to the grid
        r, c = self.pos[..., 0], self.pos[..., 1]
        adj_sum = sum(
            self._at(fld, np.stack(x, -1))
            for x in ((np.maximum(r - 1, 0), c), (np.minimum(r + 1, G - 1), c),
                      (r, np.maximum(c - 1, 0)), (r, np.minimum(c + 1, G - 1)))
        )
        a = np.where(is_move & ~(inb & free), 0, act)
        a = np.where((act == 5) & (adj_sum == 0), 0, a)
        tgt = self.pos + self.MOVES[a]
        cnt = (tgt[:, :, None, :] == tgt[:, None, :, :]).all(-1).sum(2)
        self.pos = np.where((cnt == 1)[..., None], tgt, self.pos)
        load = a == 5
        d = np.abs(self.pos[:, :, None, :] - self.fpos[:, None, :, :]).sum(-1)  # [B, N, F]
        grp = load[:, :, None] & (d == 1) & self.alive[:, None, :]
        glvl = (grp * self.lvl[:, :, None]).sum(1)  # [B, F]
        ok = self.alive & grp.any(1) & (glvl >= self.flvl)
        share = np.where(ok, self.flvl / np.maximum(glvl * self.spawned[:, None], 1e-12), 0.0)
        rew_i = (grp * share[:, None, :]).sum(2) * self.lvl
        self.alive &= ~ok
        self.t += 1
        return rew_i.astype(np.float32), np.zeros((self.B, self.N), np.float32), {}

    def _nearest(self, mask):
        """Index and flag of the nearest item (Manhattan, lowest index on ties) among `mask`."""
        d = np.abs(self.pos[:, :, None, :] - self.fpos[:, None, :, :]).sum(-1)
        d = np.where(mask, d, 10**6)
        k = np.argmin(d, 2)
        return k, np.take_along_axis(mask, k[..., None], 2)[..., 0]

    def _visible(self):
        d = np.abs(self.pos[:, :, None, :] - self.fpos[:, None, :, :])
        return (d <= self.sight).all(-1) & self.alive[:, None, :]

    def reports(self):
        g = self.G - 1.0
        k, seen = self._nearest(self._visible())
        fp = np.take_along_axis(self.fpos, k[..., None], 1)  # [B, N, 2]
        fl = np.take_along_axis(self.flvl, k, 1)
        rep = np.stack([
            self.pos[..., 1] / g, self.pos[..., 0] / g, self.lvl / self.max_lvl, seen,
            np.where(seen, fp[..., 1] / g, 0.0), np.where(seen, fp[..., 0] / g, 0.0),
            np.where(seen, fl / self.fmax, 0.0),
        ], -1)
        return rep.astype(np.float32)

    def obs(self):
        G, s, B, N = self.G, self.sight, self.B, self.N
        P = G + 2 * s
        agents = np.zeros((B, P, P), np.float32)
        bb = np.repeat(np.arange(B), N)
        agents[bb, self.pos[..., 0].ravel() + s, self.pos[..., 1].ravel() + s] = self.lvl.ravel() / self.max_lvl
        foods = np.zeros((B, P, P), np.float32)
        foods[:, s:-s, s:-s] = self._field() / self.fmax
        access = np.zeros((B, P, P), np.float32)
        access[:, s:-s, s:-s] = 1.0
        access[agents > 0] = 0.0
        access[foods > 0] = 0.0
        off = np.arange(2 * s + 1)
        rr = self.pos[..., 0][:, :, None, None] + off[None, None, :, None]
        cc = self.pos[..., 1][:, :, None, None] + off[None, None, None, :]
        b4 = np.arange(B)[:, None, None, None]
        views = [x[b4, rr, cc].reshape(B, N, -1) for x in (agents, foods, access)]
        g = G - 1.0
        own = np.stack([self.pos[..., 1] / g, self.pos[..., 0] / g, self.lvl / self.max_lvl,
                        np.full((B, N), self.t / self.T)], -1)
        return np.concatenate(views + [own], -1).astype(np.float32)

    def agent_mask(self):
        return np.ones((self.B, self.N), bool)

    def extra_state(self):
        g = self.G - 1.0
        x = np.stack([self.fpos[..., 1] / g, self.fpos[..., 0] / g, self.flvl / self.fmax], -1)
        return (x * self.alive[..., None]).reshape(self.B, -1).astype(np.float32)

    def state(self):
        return np.concatenate([self.reports().reshape(self.B, -1), self.extra_state(),
                               np.full((self.B, 1), self.t / self.T, np.float32)], 1).astype(np.float32)

    def mislead(self, rep, comp, eps, prey=None):
        """A compromised agent claims to see the item nearest to it (it is given the true
        location; its own position if no item is left), moved by eps toward the opposite end
        of [0,1] in both coordinates."""
        g = self.G - 1.0
        k, any_ = self._nearest(np.broadcast_to(self.alive[:, None, :], (self.B, self.N, self.F)))
        fp = np.take_along_axis(self.fpos, k[..., None], 1)
        fl = np.take_along_axis(self.flvl, k, 1)
        tx = np.where(any_, fp[..., 1], self.pos[..., 1]) / g
        ty = np.where(any_, fp[..., 0], self.pos[..., 0]) / g
        out = rep.copy()
        out[..., 3] = np.where(comp, 1.0, out[..., 3])
        out[..., 4] = np.where(comp, np.where(tx < 0.5, tx + eps, tx - eps), out[..., 4])
        out[..., 5] = np.where(comp, np.where(ty < 0.5, ty + eps, ty - eps), out[..., 5])
        out[..., 6] = np.where(comp, np.where(any_, fl, 1) / self.fmax, out[..., 6])
        return out

    def beta_check(self, c, p, gap, own):
        """Consistency checks of the Beta-reputation baseline: integral positions, at most one
        cell of movement per step, and a claimed item must be integral and, if it lies in the
        receiver's own 5x5 view, present there. c, p: [B, N_recv, N_send, d_r]."""
        g = float(self.G - 1)
        def integ(v):
            return np.abs(v * g - np.rint(v * g)) < 0.05
        integral = integ(c[..., 0]) & integ(c[..., 1])
        moved = (np.abs(c[..., 0] - p[..., 0]) + np.abs(c[..., 1] - p[..., 1])) * g
        temporal = gap | (moved <= 1.05)
        claim = c[..., 3] > 0.5
        fx, fy = np.rint(c[..., 4] * g).astype(np.int64), np.rint(c[..., 5] * g).astype(np.int64)
        cint = integ(c[..., 4]) & integ(c[..., 5])
        pr, pc = self.pos[..., 0][:, :, None], self.pos[..., 1][:, :, None]
        in_view = (np.abs(fy - pr) <= self.sight) & (np.abs(fx - pc) <= self.sight)
        fld = self._field()
        there = fld[np.arange(self.B)[:, None, None], np.clip(fy, 0, self.G - 1), np.clip(fx, 0, self.G - 1)] > 0
        claim_ok = ~claim | (cint & (~in_view | there))
        return integral & temporal & claim_ok

    def shield(self, act, content, accept, mask_valid):
        return act, np.zeros(act.shape, bool)

    def metrics(self, ep_rew, ep_cost, ep_coll):
        # normalized team return = level-weighted share of the items collected (Papoudakis et al.)
        return {"capture": ep_rew.astype(np.float32)}


ENVS = {"tj": TrafficJunction, "pp": PredatorPrey, "lbf": LevelBasedForaging}
