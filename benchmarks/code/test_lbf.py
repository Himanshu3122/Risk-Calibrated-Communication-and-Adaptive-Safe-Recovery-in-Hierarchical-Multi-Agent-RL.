"""Check the vectorized Level-Based Foraging (envs.LevelBasedForaging) against the official
package lbforaging 2.0.0 (run with a Python that has lbforaging installed).

1. Transitions: the official environment is put into the same state as ours, both receive
   the same random joint actions (load is over-sampled), and positions, remaining items and
   rewards are compared at every step.
2. Observations: our three view layers against the official grid observation.
3. Initial states: distribution of agent levels, item levels, item cells and item count
   over many resets of both implementations.

Usage: python test_lbf.py [n_episodes] [n_resets]
"""

import sys

import numpy as np
from lbforaging.foraging.environment import ForagingEnv

from envs import LevelBasedForaging

E = LevelBasedForaging
n_ep = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
n_reset = int(sys.argv[2]) if len(sys.argv) > 2 else 20000


def official(grid=False):
    env = ForagingEnv(players=E.N, min_player_level=1, max_player_level=E.max_lvl, min_food_level=1,
                      max_food_level=None, field_size=(E.G, E.G), max_num_food=E.F, sight=E.sight,
                      max_episode_steps=E.T, force_coop=False, grid_observation=False, penalty=0.0)
    if grid:
        # lbforaging 2.0.0 builds the grid observation space with a wrong shape under
        # gymnasium 1.x; switch the instance to grid observations with a correct space
        import gymnasium as gym
        v = 2 * E.sight + 1
        sp = gym.spaces.Box(low=0.0, high=100.0, shape=(3, v, v), dtype=np.float32)
        env._grid_observation = True
        env.observation_space = gym.spaces.Tuple(tuple([sp] * E.N))
    env.reset(seed=0)
    return env


def sync(off, ours):
    off.field = ours._field()[0].astype(np.int32)
    for i, p in enumerate(off.players):
        p.setup((int(ours.pos[0, i, 0]), int(ours.pos[0, i, 1])), int(ours.lvl[0, i]), off.field_size)
    off._food_spawned = off.field.sum()
    off.current_step = ours.t
    off._game_over = False
    off._gen_valid_moves()


# ---------------------------------------------------------------- 1 + 2: transitions, views
rng = np.random.default_rng(0)
off, offg = official(), official(grid=True)
ours = E()
n_steps = n_loads = n_mismatch = n_view_mismatch = 0
ret_ours, ret_off = [], []
for ep in range(n_ep):
    ours.reset(1, rng)
    sync(off, ours)
    sync(offg, ours)
    ro = rf = 0.0
    for t in range(E.T):
        # views before the step
        v = ours.obs()[0, :, :75].reshape(E.N, 3, 5, 5)
        og = offg._make_gym_obs()
        for i in range(E.N):
            ref = og[i].copy()
            ref[0] /= E.max_lvl
            ref[1] /= ours.fmax
            if not np.allclose(v[i], ref, atol=1e-6):
                n_view_mismatch += 1
        p = np.array([0.12, 0.12, 0.12, 0.12, 0.12, 0.40])
        act = rng.choice(6, size=(1, E.N), p=p)
        r_o, _, _ = ours.step(act)
        _, r_f, _, _, _ = off.step([int(a) for a in act[0]])
        sync(offg, ours)
        offg.current_step = ours.t
        pos_f = np.array([pl.position for pl in off.players])
        n_steps += 1
        n_loads += int((np.array(r_f) > 0).any())
        bad = (not np.array_equal(pos_f, ours.pos[0]) or not np.array_equal(off.field, ours._field()[0])
               or not np.allclose(r_o[0], np.array(r_f), atol=1e-6))
        if bad:
            n_mismatch += 1
            if n_mismatch <= 3:
                print("MISMATCH ep", ep, "t", t, "act", act[0], "\n pos ours", ours.pos[0].tolist(),
                      "off", pos_f.tolist(), "\n rew ours", r_o[0], "off", r_f)
            sync(off, ours)
        ro += float(r_o.sum())
        rf += float(np.sum(r_f))
    ret_ours.append(ro)
    ret_off.append(rf)
print(f"transitions: {n_steps} steps, {n_loads} with a successful load, mismatches {n_mismatch}")
print(f"views: {n_steps * E.N} agent views compared, mismatches {n_view_mismatch}")
print(f"random-policy return: ours {np.mean(ret_ours):.4f}, official {np.mean(ret_off):.4f}")

# ---------------------------------------------------------------- 3: initial-state distribution
B = n_reset
ours.reset(B, np.random.default_rng(1))
o_lvl = ours.lvl.ravel()
o_fl = ours.flvl[ours.alive]
o_cells = (ours.fpos[ours.alive][:, 0] * E.G + ours.fpos[ours.alive][:, 1])
o_cnt = ours.alive.sum(1)
f_lvl, f_fl, f_cells, f_cnt = [], [], [], []
off = official()
for k in range(B):
    off.reset(seed=10_000 + k)
    f_lvl += [pl.level for pl in off.players]
    rr, cc = np.nonzero(off.field)
    f_fl += off.field[rr, cc].tolist()
    f_cells += (rr * E.G + cc).tolist()
    f_cnt.append(len(rr))


def chi2(a, b, K):
    from math import fsum
    ha, hb = np.bincount(a, minlength=K).astype(float), np.bincount(b, minlength=K).astype(float)
    m = (ha + hb) > 0
    ha, hb = ha[m], hb[m]
    na, nb = ha.sum(), hb.sum()
    stat = fsum(((ha * np.sqrt(nb / na) - hb * np.sqrt(na / nb)) ** 2 / (ha + hb)).tolist())
    return stat, int(m.sum()) - 1


try:
    from scipy.stats import chi2 as C2
    pv = lambda s, df: float(C2.sf(s, df))  # noqa: E731
except Exception:  # scipy not installed in the reference environment
    pv = lambda s, df: float("nan")  # noqa: E731
for name, a, b, K in [("agent level", o_lvl, np.array(f_lvl), 3), ("item level", o_fl, np.array(f_fl), 7),
                      ("item cell", o_cells, np.array(f_cells), E.G * E.G), ("item count", o_cnt, np.array(f_cnt), E.F + 1)]:
    s, df = chi2(np.asarray(a), np.asarray(b), K)
    print(f"{name}: mean ours {np.mean(a):.4f} official {np.mean(b):.4f}  chi2 {s:.1f} df {df} p {pv(s, df):.3f}")
