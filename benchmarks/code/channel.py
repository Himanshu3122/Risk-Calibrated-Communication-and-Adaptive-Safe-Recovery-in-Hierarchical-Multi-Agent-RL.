"""Vectorized faulty channel (port of the HierFire channel model, paper Eq. 2).

Every ordered link (sender j -> receiver i, i != j) is subject to Bernoulli loss,
Gilbert-Elliott bursty loss, uniform delay, per-message Gaussian corruption, replay of
an older report with fresh metadata, and misleading reports from compromised senders
(fixed heuristic, optionally ramped: slow drift). Receivers hold the newest delivered
message per link and observe metadata (arrival flag, age, sequence gap).
Labels: fresh = arrived this step with age <= 1; unaltered = content equals the
sender's true report at the send step. Arrays are indexed [B, receiver, sender, ...].
"""

from __future__ import annotations

import numpy as np

W = 10  # pending-buffer length (max total delay 9)
HMAX = 16  # sender history for replay


def empty_spec(B, N):
    return {
        "p_loss": np.zeros(B),
        "ge": np.zeros(B, bool),
        "pgb": np.zeros(B),
        "pbg": np.ones(B),
        "dmax": np.zeros(B, np.int64),
        "corr_p": np.zeros(B),
        "corr_sigma": np.zeros(B),
        "corr_ff": np.full(B, 0.3),
        "replay_p": np.zeros(B),
        "rmin": np.ones(B, np.int64),
        "rmax": np.ones(B, np.int64),
        "comp": np.zeros((B, N), bool),
        "eps": np.zeros(B),
        "drift": np.zeros(B),
        "relay": np.zeros((B, N, N), bool),
        "relay_loss": np.zeros(B),
    }


class Channel:
    def __init__(self, env):
        self.env = env
        self.N = env.N
        self.d = env.d_r

    def reset(self, spec, rng):
        B, N, d = self.env.B, self.N, self.d
        self.B = B
        self.spec = spec
        self.rng = rng
        pi_b = np.where(spec["ge"], spec["pgb"] / np.maximum(spec["pgb"] + spec["pbg"], 1e-9), 0.0)
        self.z = rng.random((B, N, N)) < pi_b[:, None, None]
        self.hist = np.zeros((B, N, HMAX, d), np.float32)
        self.p_content = np.zeros((B, N, N, W, d), np.float32)
        self.p_label = np.zeros((B, N, N, W), bool)
        self.p_send = np.full((B, N, N, W), -100, np.int64)
        self.p_arr = np.full((B, N, N, W), 10**6, np.int64)
        self.p_lost = np.ones((B, N, N, W), bool)
        self.held = np.zeros((B, N, N, d), np.float32)
        self.prev_held = np.zeros((B, N, N, d), np.float32)
        self.held_send = np.full((B, N, N), -100, np.int64)
        self.held_label = np.zeros((B, N, N), bool)
        self.valid = np.zeros((B, N, N), bool)
        self.offdiag = ~np.eye(N, dtype=bool)[None]

    def step(self, t, true_rep):
        s, rng = self.spec, self.rng
        B, N, d = self.B, self.N, self.d
        # fixed-shape draws (common random numbers across methods)
        u_ge = rng.random((B, N, N))
        u_loss = rng.random((B, N, N))
        u_relay = rng.random((B, N, N))
        u_delay = rng.random((B, N, N))
        u_rdel = rng.random((B, N, N))
        u_rep = rng.random((B, N, N))
        u_rk = rng.random((B, N, N))
        u_corr = rng.random((B, N, N))
        u_ff = rng.random((B, N, N, d))
        noise = rng.standard_normal((B, N, N, d)).astype(np.float32)

        # misleading senders (sender-level)
        eps = s["eps"] * np.where(s["drift"] > 0, np.minimum(1.0, t / np.maximum(s["drift"], 1e-9)), 1.0)
        sent = self.env.mislead(true_rep, s["comp"], eps[:, None])
        self.hist[:, :, t % HMAX] = sent
        content = np.broadcast_to(sent[:, None, :, :], (B, N, N, d)).copy()
        # replay with fresh metadata (link-level)
        rep_m = u_rep < s["replay_p"][:, None, None]
        span = (s["rmax"] - s["rmin"] + 1)[:, None, None]
        k = s["rmin"][:, None, None] + np.floor(u_rk * span).astype(np.int64)
        src = np.maximum(t - k, 0) % HMAX
        bi = np.arange(B)[:, None, None]
        ji = np.arange(N)[None, None, :]
        old = self.hist[bi, ji, src]  # [B, R, S, d]
        content = np.where(rep_m[..., None], old, content)
        # corruption (link-level)
        cm = (u_corr < s["corr_p"][:, None, None])[..., None] & (u_ff < s["corr_ff"][:, None, None, None])
        content = np.where(cm, np.clip(content + s["corr_sigma"][:, None, None, None] * noise, 0, 1), content)
        content = content.astype(np.float32)
        truth = np.broadcast_to(true_rep[:, None, :, :], (B, N, N, d))
        label = (np.abs(content - truth) < 1e-6).all(-1)

        # Gilbert-Elliott state update
        ge = s["ge"][:, None, None]
        to_bad = (~self.z) & (u_ge < s["pgb"][:, None, None])
        to_good = self.z & (u_ge < s["pbg"][:, None, None])
        self.z = np.where(ge, (self.z | to_bad) & ~to_good, False)
        lost = (u_loss < s["p_loss"][:, None, None]) | self.z
        lost |= s["relay"] & (u_relay < s["relay_loss"][:, None, None])
        delay = np.floor(u_delay * (s["dmax"][:, None, None] + 1)).astype(np.int64)
        delay += np.where(s["relay"], 1 + np.floor(u_rdel * 3).astype(np.int64), 0)
        slot = t % W
        self.p_content[:, :, :, slot] = content
        self.p_label[:, :, :, slot] = label
        self.p_send[:, :, :, slot] = t
        self.p_arr[:, :, :, slot] = t + delay
        self.p_lost[:, :, :, slot] = lost | ~self.offdiag

        cand = (self.p_arr <= t) & (self.p_send > self.held_send[..., None]) & ~self.p_lost
        arrived = cand.any(-1)
        best = np.argmax(np.where(cand, self.p_send, -10**6), -1)
        new_send = np.take_along_axis(self.p_send, best[..., None], -1)[..., 0]
        new_content = np.take_along_axis(self.p_content, best[..., None, None], -2)[..., 0, :]
        new_label = np.take_along_axis(self.p_label, best[..., None], -1)[..., 0]
        gap = arrived & (new_send > np.maximum(self.held_send, -1) + 1)
        self.prev_held = np.where(arrived[..., None] & self.valid[..., None], self.held, self.prev_held)
        self.held = np.where(arrived[..., None], new_content, self.held)
        self.held_label = np.where(arrived, new_label, self.held_label)
        self.held_send = np.where(arrived, new_send, self.held_send)
        self.valid = self.valid | arrived
        age = np.where(self.valid, t - self.held_send, 0)
        y_ch = arrived & (age <= 1)
        meta = np.stack([arrived, np.minimum(age, 20) / 10.0, gap], -1).astype(np.float32)
        meta = np.where(self.valid[..., None], meta, 0.0)
        return {
            "content": self.held.copy(),
            "prev": np.where(self.valid[..., None], self.prev_held, 0.0).astype(np.float32),
            "valid": self.valid.copy(),
            "meta": meta,
            "y_ch": y_ch,
            "y_cr": self.held_label.copy(),
            "arrived": arrived,
            "sent_bytes": float(self.offdiag.sum() * B * d * 4),
        }


# ---------------------------------------------------------------- fault conditions
def _bench_scale(env_name):
    # time scales relative to episode length (HierFire used 200-step episodes)
    if env_name == "tj":
        return dict(burst=4, dmax=3, rmin=2, rmax=5, drift=10, u1_burst=6)
    return dict(burst=8, dmax=6, rmin=5, rmax=15, drift=20, u1_burst=12)


ISOLATED = ["F1", "F2", "F3", "F4", "F5", "F6"]
COMPOUND = ["C1", "C2", "C3"]
HELDOUT = ["U1", "U2", "U3", "U4"]
EVAL_CONDITIONS = ["clean"] + ISOLATED + COMPOUND + HELDOUT


def _ge(spec, b, burst, share):
    pbg = 1.0 / burst
    spec["ge"][b] = True
    spec["pbg"][b] = pbg
    spec["pgb"][b] = share * pbg / (1 - share)


def _comp(spec, b, k, eps, rng, N):
    idx = rng.permutation(N)[:k]
    spec["comp"][b, idx] = True
    spec["eps"][b] = eps


def apply_condition(spec, b, cond, env_name, N, rng, randomize=False, loss_override=None):
    """Fill fault parameters of env index b for condition `cond`. With randomize=True the
    parameters are drawn from the training ranges (curriculum); otherwise the fixed
    evaluation settings are used (Table: benchmark fault conditions)."""
    sc = _bench_scale(env_name)
    R = (lambda lo, hi: rng.uniform(lo, hi)) if randomize else None

    def pick(fixed, lo, hi):
        return R(lo, hi) if randomize else fixed

    parts = {"C1": ["F1", "F4"], "C2": ["F2", "F6"], "C3": ["F3", "F5", "F6"]}.get(cond, [cond])
    for c in parts:
        if c == "F1":
            spec["p_loss"][b] = pick(0.3, 0.1, 0.4)
        elif c == "F2":
            _ge(spec, b, pick(sc["burst"], 0.6 * sc["burst"], 1.4 * sc["burst"]), pick(0.25, 0.1, 0.3))
        elif c == "F3":
            spec["dmax"][b] = int(round(pick(sc["dmax"], 1, sc["dmax"])))
        elif c == "F4":
            spec["corr_p"][b] = 0.5
            spec["corr_sigma"][b] = pick(0.5, 0.3, 0.6)
        elif c == "F5":
            spec["replay_p"][b] = pick(0.5, 0.2, 0.5)
            spec["rmin"][b], spec["rmax"][b] = sc["rmin"], sc["rmax"]
        elif c == "F6":
            k = int(rng.integers(1, 3)) if randomize else 2
            _comp(spec, b, k, pick(0.4, 0.2, 0.4), rng, N)
        elif c == "U1":
            _ge(spec, b, sc["u1_burst"], 0.35)
            spec["corr_p"][b], spec["corr_sigma"][b] = 0.6, 0.8
            _comp(spec, b, 2, 0.5, rng, N)
        elif c == "U2":
            m = rng.random((N, N)) < 0.25
            np.fill_diagonal(m, False)
            spec["relay"][b] = m
            spec["relay_loss"][b] = 0.15
        elif c == "U3":
            _comp(spec, b, 3, 0.4, rng, N)
        elif c == "U4":
            _comp(spec, b, 2, 0.4, rng, N)
            spec["drift"][b] = sc["drift"]
        elif c == "clean":
            pass
        elif c.startswith("L"):
            spec["p_loss"][b] = float(loss_override)
        else:
            raise ValueError(c)


def make_spec(B, N, env_name, cond, rng, loss=None):
    spec = empty_spec(B, N)
    for b in range(B):
        apply_condition(spec, b, cond, env_name, N, rng, loss_override=loss)
    return spec


def curriculum_spec(B, N, env_name, frac, rng, clean_only=False):
    """Three-stage curriculum (clean / isolated / compound) over 20% / 40% / 40% of training.
    In the last two stages each environment draws a condition (with randomized parameters);
    a share of environments stays clean so that clean behaviour is not forgotten."""
    spec = empty_spec(B, N)
    if clean_only or frac < 0.2:
        return spec
    pool = ISOLATED if frac < 0.6 else ISOLATED + COMPOUND
    for b in range(B):
        if rng.random() < 0.15:
            continue
        c = pool[rng.integers(len(pool))]
        apply_condition(spec, b, c, env_name, N, rng, randomize=True)
    return spec
