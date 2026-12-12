"""RiCoR message-level components, baselines, PPO-Lagrangian training, and evaluation on the
benchmark tasks of envs.py. Equation numbers refer to the manuscript.

Reused verbatim from the paper's code base (Github/src/ricor/core): Beta posterior and
variance (Eqs. 4-5), reliability and LCB (Eq. 6), evidential loss (Eq. 12), KL and gate
(Eqs. 7-8). Everything else is a compact re-implementation for flat (non-hierarchical)
teams: every agent is both a sender and a receiver, and the team mode is shared.
"""

from __future__ import annotations

import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "Github", "src"))
from ricor.core.gate import categorical_kl, decision_sensitivity, gate_weights  # noqa: E402
from ricor.core.reliability import beta_from_evidence, beta_mean_var, reliability, reliability_loss  # noqa: E402

from channel import Channel, curriculum_spec, make_spec  # noqa: E402
from envs import ENVS  # noqa: E402

# ---------------------------------------------------------------- method registry
BASE = dict(
    gate="all", curriculum=True, shield=False, drop=0.0, noise=0.0, modes="none",
    kappa=1.0, lam_u=1.0, split=True, unc=True,
)
METHODS = {
    "comm_mappo": dict(gate="all", curriculum=False),
    "comm_drop": dict(gate="all", drop=0.2, noise=0.05),
    "admac": dict(gate="joint"),
    "beta_rep": dict(gate="beta"),
    "hpsf": dict(gate="predict", shield=True),
    "ricor": dict(gate="ricor", modes="learned", shield=True),
    "oracle": dict(gate="oracle", shield=True),
    "no_comm": dict(gate="none", shield=True),
    "ricor_no_split": dict(gate="ricor", modes="learned", shield=True, split=False),
    "ricor_no_unc": dict(gate="ricor", modes="learned", shield=True, unc=False),
    "ricor_kappa0": dict(gate="ricor", modes="learned", shield=True, kappa=0.0),
    "ricor_fixed": dict(gate="ricor", modes="fixed", shield=True),
    "ricor_no_shield": dict(gate="ricor", modes="learned", shield=False),
    # TJ follow-up 3 (decided after the main study): shield that treats unaccepted reports as unknown
    "ricor_reach": dict(gate="ricor", modes="learned", shield="reach"),
    "oracle_reach": dict(gate="oracle", shield="reach"),
}


def method_cfg(name):
    c = dict(BASE)
    c.update(METHODS[name])
    return c


HP = dict(
    B=32, lr_actor=1e-3, lr_critic=1e-3, lr_rel=3e-3, gamma=0.99, gae=0.95, clip=0.2, epochs=4,
    minibatches=2, ent=0.01, max_grad=0.5, hidden=64, d_m=32, heads=4, n_quant=16, cred_width=64,
    gru_ch=32, tau0=0.5, Tg=0.1, alpha=0.9, eta_lam=0.05, lam_max=20.0, budget=2.0, H=2, L=3,
    c_sw=0.05, beta_kl_max=0.05, rel_steps=4,
)
N_MODES = 3  # normal, selective, fallback (verify mode needs border views; HierFire only)
XI_DIM = 6 + N_MODES


def mlp(i, h, o, act=nn.Tanh):
    return nn.Sequential(nn.Linear(i, h), act(), nn.Linear(h, h), act(), nn.Linear(h, o))


class Actor(nn.Module):
    """Shared policy with gated multi-head attention over held messages and a null slot (Eq. 9)."""

    def __init__(self, do, dr, A, hid, dm, heads):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(do, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh())
        self.emb = nn.Sequential(nn.Linear(dr, dm), nn.Tanh())
        self.q, self.k, self.v = nn.Linear(hid, dm), nn.Linear(dm, dm), nn.Linear(dm, dm)
        self.null_k = nn.Parameter(torch.zeros(dm))
        self.null_v = nn.Parameter(torch.zeros(dm))
        self.out = nn.Linear(dm, hid)
        self.head = nn.Sequential(nn.Linear(2 * hid + N_MODES, hid), nn.Tanh(), nn.Linear(hid, A))
        self.h, self.dk = heads, dm // heads

    def forward(self, obs, content, w, valid, mode1h):
        M, S, _ = content.shape
        h = self.enc(obs)
        e = self.emb(content)
        q = self.q(h).view(M, 1, self.h, self.dk)
        k = torch.cat([self.null_k.expand(M, 1, -1), self.k(e)], 1).view(M, S + 1, self.h, self.dk)
        v = torch.cat([self.null_v.expand(M, 1, -1), self.v(e)], 1).view(M, S + 1, self.h, self.dk)
        logit = (q * k).sum(-1) / math.sqrt(self.dk)  # [M, S+1, heads]
        wl = torch.cat([torch.ones(M, 1), w], 1).clamp_min(1e-8).log()
        ok = torch.cat([torch.ones(M, 1, dtype=torch.bool), valid], 1)
        logit = torch.where(ok[..., None], logit + wl[..., None], torch.full_like(logit, -1e9))
        att = torch.softmax(logit, 1)
        c = (att[..., None] * v).sum(1).reshape(M, -1)
        return self.head(torch.cat([h, self.out(c), mode1h], -1))


class Nets(nn.Module):
    def __init__(self, env, cfg):
        super().__init__()
        d, do, A, N = env.d_r, env.obs_dim, env.n_actions, env.N
        hp = HP
        self.actor = Actor(do, d, A, hp["hidden"], hp["d_m"], hp["heads"])
        ds = N * d + (3 if env.name == "pp" else 1 + getattr(env, "extra_state_dim", 0)) + N_MODES + do + N
        self.V = mlp(ds, 128, 1)
        self.VC = mlp(ds, 128, 1)
        self.QC = mlp(do, hp["hidden"], A * hp["n_quant"])
        self.gru = nn.GRUCell(3, hp["gru_ch"])
        self.ch_out = nn.Linear(hp["gru_ch"] + 3, 1)  # GRU state + current metadata (skip)
        self.cred = mlp(4 * d, hp["cred_width"], 2, nn.ReLU)
        self.joint = mlp(4 * d + 3, hp["cred_width"], 1, nn.ReLU)  # ADMAC-style joint head
        self.joint_ev = mlp(4 * d + 3, hp["cred_width"], 2, nn.ReLU)  # w/o split: joint evidential
        self.pred_gru = nn.GRUCell(d + 4, 64)  # HPSF predictor
        self.pred_out = nn.Linear(64, d)
        self.sel = mlp(XI_DIM, 64, N_MODES)
        self.Vsel = mlp(XI_DIM, 64, 1)
        self.A, self.N, self.d = A, N, d


def cvar_quantiles(q, alpha):
    n = q.shape[-1]
    taus = (torch.arange(n, dtype=torch.float32) + 0.5) / n
    sel = taus > alpha
    return q[..., sel].mean(-1)


# ---------------------------------------------------------------- rollout
class Runner:
    def __init__(self, env_name, method, seed):
        self.env = ENVS[env_name]()
        self.env_name = env_name
        self.method = method
        self.cfg = method_cfg(method)
        self.seed = seed
        torch.manual_seed(seed)
        self.nets = Nets(self.env, self.cfg)
        self.T_ch = 1.0
        self.T_cr = 1.0
        self.lam = 0.0
        n = self.nets
        self.opt_actor = torch.optim.Adam(list(n.actor.parameters()) + list(n.sel.parameters()), lr=HP["lr_actor"])
        self.opt_critic = torch.optim.Adam(
            list(n.V.parameters()) + list(n.VC.parameters()) + list(n.QC.parameters()) + list(n.Vsel.parameters()),
            lr=HP["lr_critic"],
        )
        rel = (
            list(n.gru.parameters()) + list(n.ch_out.parameters()) + list(n.cred.parameters())
            + list(n.joint.parameters()) + list(n.joint_ev.parameters())
            + list(n.pred_gru.parameters()) + list(n.pred_out.parameters())
        )
        self.opt_rel = torch.optim.Adam(rel, lr=HP["lr_rel"])
        self.tgen = torch.Generator().manual_seed(seed + 12345)

    # ---- reliability for the RiCoR family / ADMAC
    def _features(self, msg, own):
        content, prev, valid = msg["content"], msg["prev"], msg["valid"]
        c = np.where(valid[..., None], content, np.nan)
        with np.errstate(all="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                med = np.nanmedian(c, axis=2)
        med = np.nan_to_num(med, nan=0.0)
        f = np.concatenate(
            [content, content - prev, content - med[:, :, None, :], np.broadcast_to(own[:, :, None, :], content.shape)], -1
        )
        return f.astype(np.float32)

    def rollout(self, spec, env_rng, ch_rng, train=True, greedy=False, collect_rel=False, train_noise=False):
        env, cfg, n = self.env, self.cfg, self.nets
        B = spec["p_loss"].shape[0]
        env.reset(B, env_rng)
        if self.env_name == "pp":
            self._prey_state = (env.prey / (env.G - 1.0)).astype(np.float32)
        chan = Channel(env)
        chan.reset(spec, ch_rng)
        N, d, T = env.N, env.d_r, env.T
        M = B * N
        gate = cfg["gate"]
        h_ch = torch.zeros(B * N * N, HP["gru_ch"])
        h_pr = torch.zeros(B * N * N, 64)
        ba = np.zeros((B, N, N))
        bb = np.zeros((B, N, N))
        mode = np.zeros(B, np.int64)
        since = np.full(B, 100)
        good_run = np.zeros(B, np.int64)
        outage = np.zeros((B, N))
        last_acc = np.zeros((B, N, N, d), np.float32)
        has_acc = np.zeros((B, N, N), bool)
        sh_last = np.zeros((B, N, N, d), np.float32)  # reachability shield memory
        sh_age = np.zeros((B, N, N), np.int64)
        sh_has = np.zeros((B, N, N), bool)
        traj = {k: [] for k in [
            "obs", "content", "w", "valid", "mode", "act", "act_exec", "logp", "mask", "state", "rew", "cost",
            "xi", "mact", "mlogp", "switch", "meta", "feat", "y_ch", "y_cr", "relvalid", "truth", "pin",
        ]}
        stats = dict(acc=[], rho=[], ych=[], ycr=[], wv=[], shield=0, ep_cost=np.zeros(B), ep_rew=np.zeros(B),
                     ep_coll=np.zeros(B), modes=np.zeros(N_MODES), lat=0.0, queries=0)
        eye = np.eye(N, dtype=bool)[None]
        xs_hist = []
        for t in range(T):
            rep = env.reports()
            if train and hasattr(env, "extra_state"):
                xs_hist.append(env.extra_state())
            msg = chan.step(t, rep)
            obs = env.obs()
            amask = env.agent_mask()
            content, valid = msg["content"].copy(), msg["valid"] & ~eye
            t0 = time.perf_counter()
            feat = None
            rho_bar = None
            sigma = np.zeros((B, N, N), np.float32)
            rho_low = None
            if gate in ("ricor", "joint") or collect_rel:
                feat = self._features(msg, rep)
            with torch.no_grad():
                if gate == "all":
                    w = valid.astype(np.float32)
                    if train_noise and cfg["drop"] > 0:
                        dropm = env_rng.random(valid.shape) < cfg["drop"]
                        valid = valid & ~dropm
                        content = content + cfg["noise"] * env_rng.standard_normal(content.shape).astype(np.float32)
                        w = valid.astype(np.float32)
                elif gate == "none":
                    valid = np.zeros_like(valid)
                    w = np.zeros(valid.shape, np.float32)
                elif gate == "oracle":
                    w = (msg["y_ch"] & msg["y_cr"]).astype(np.float32)
                elif gate == "beta":
                    pos = self._beta_check(msg, rep)
                    arr = msg["arrived"]
                    ba = np.where(arr, 0.95 * ba + pos, ba)
                    bb = np.where(arr, 0.95 * bb + (~pos), bb)
                    E = (ba + 1) / (ba + bb + 2)
                    rho_bar = E
                    w = torch.sigmoid(torch.tensor((E - HP["tau0"]) / HP["Tg"])).numpy().astype(np.float32)
                elif gate == "predict":
                    x = torch.tensor(np.concatenate([content, valid[..., None], msg["meta"]], -1).reshape(-1, d + 4))
                    h_pr = n.pred_gru(x, h_pr)
                    pred = n.pred_out(h_pr).view(B, N, N, d).numpy()
                    fresh = msg["arrived"] & (msg["meta"][..., 1] * 10 <= 1)
                    content = np.where((fresh & valid)[..., None], content, pred).astype(np.float32)
                    valid = ~eye.repeat(B, 0)
                    w = valid.astype(np.float32)
                elif gate == "joint":
                    x = torch.tensor(np.concatenate([feat, msg["meta"]], -1))
                    logit = n.joint(x)[..., 0] / self.T_ch
                    rho_bar = torch.sigmoid(logit).numpy()
                    w = torch.sigmoid(torch.tensor((rho_bar - HP["tau0"]) / HP["Tg"])).numpy()
                elif gate == "ricor":
                    w, rho_bar, rho_low, sigma, psi, h_ch = self._ricor_gate(
                        msg, feat, obs, content, valid, mode, h_ch, B, N
                    )
                if gate != "ricor":
                    psi = np.zeros((B, N, N), np.float32)
                    rho_low = rho_bar
                w = np.where(valid, w, 0.0).astype(np.float32)
                w_gate = w.copy()
                # ---- operating modes
                xi = None
                if cfg["modes"] != "none":
                    acc_raw = valid & (w >= 0.5)
                    last_acc = np.where(acc_raw[..., None], content, last_acc)
                    xi = self._xi(rho_low, psi, sigma, valid, amask, outage, since, mode)
                    if cfg["modes"] == "learned":
                        lg = n.sel(torch.tensor(xi))
                        if greedy:
                            target = lg.argmax(-1)
                        else:
                            target = torch.multinomial(torch.softmax(lg, -1), 1, generator=self.tgen)[:, 0]
                        mlogp = torch.log_softmax(lg, -1).gather(1, target[:, None])[:, 0].numpy()
                        target = target.numpy()
                    else:
                        target, good_run = self._fixed_rule(rho_low, valid, amask, outage, mode, good_run)
                        mlogp = np.zeros(B)
                    admissible = (since >= HP["H"]) | (target == 2)
                    new_mode = np.where(admissible, target, mode)
                    switch = new_mode != mode
                    since = np.where(switch, 0, since + 1)
                    mode = new_mode
                    sel_m = (mode == 1)[:, None, None] & valid & (w < 0.5)
                    content = np.where((sel_m & has_acc)[..., None], last_acc, content)
                    w = np.where(sel_m & has_acc, 0.5, w)
                    valid = valid & ~(sel_m & ~has_acc)
                    fb = (mode == 2)[:, None, None]
                    valid = valid & ~fb
                    w = np.where(valid, w, 0.0).astype(np.float32)
                    has_acc = has_acc | acc_raw
                    stats["modes"] += np.bincount(mode, minlength=N_MODES)
                mode1h = np.eye(N_MODES, dtype=np.float32)[mode]
                # ---- policy
                ob_t = torch.tensor(obs.reshape(M, -1))
                logits = n.actor(
                    ob_t, torch.tensor(content.reshape(M, N, d)), torch.tensor(w.reshape(M, N)),
                    torch.tensor(valid.reshape(M, N)), torch.tensor(np.repeat(mode1h, N, 0)),
                )
                if greedy:
                    a = logits.argmax(-1)
                else:
                    a = torch.multinomial(torch.softmax(logits, -1), 1, generator=self.tgen)[:, 0]
                logp = torch.log_softmax(logits, -1).gather(1, a[:, None])[:, 0].numpy().reshape(B, N)
                a = a.numpy().reshape(B, N)
            stats["lat"] += time.perf_counter() - t0
            a_exec = a
            if cfg["shield"] == "reach":
                acc_raw = msg["valid"] & ~eye & (w_gate >= 0.5)
                age_now = np.rint(msg["meta"][..., 1] * 10).astype(np.int64)
                sh_last = np.where(acc_raw[..., None], msg["content"], sh_last)
                sh_age = np.where(acc_raw, age_now, sh_age + 1)
                sh_has = sh_has | acc_raw
                a_exec, trig = env.shield_reach(a, content, w >= 0.5, valid, acc_raw, sh_last, sh_age, sh_has)
                stats["shield"] += int(trig.sum())
            elif cfg["shield"]:
                a_exec, trig = env.shield(a, content, w >= 0.5, valid)
                stats["shield"] += int(trig.sum())
            r, c, info = env.step(a_exec)
            # ---- record
            stats["ep_rew"] += r.sum(1)
            stats["ep_cost"] += c.sum(1)
            if "coll" in info:
                stats["ep_coll"] += info["coll"]
            rv = valid_raw = msg["valid"] & ~eye
            if rho_bar is not None:
                stats["rho"].append(rho_bar[rv])
                stats["ych"].append(msg["y_ch"][rv])
                stats["ycr"].append(msg["y_cr"][rv])
            stats["acc"].append((msg["y_ch"] & msg["y_cr"])[rv])
            stats["wv"].append((w_gate >= 0.5)[rv] if gate not in ("predict",) else np.ones(rv.sum(), bool))
            if train:
                traj["obs"].append(obs)
                traj["content"].append(content)
                traj["w"].append(w)
                traj["valid"].append(valid)
                traj["mode"].append(mode1h)
                traj["act"].append(a)
                traj["act_exec"].append(a_exec)
                traj["logp"].append(logp)
                traj["mask"].append(amask)
                traj["rew"].append(r)
                traj["cost"].append(c)
                traj["meta"].append(msg["meta"])
                traj["y_ch"].append(msg["y_ch"])
                traj["y_cr"].append(msg["y_cr"])
                traj["relvalid"].append(valid_raw)
                traj["truth"].append(np.broadcast_to(rep[:, None], (B, N, N, d)).copy())
                if feat is not None:
                    traj["feat"].append(feat)
                if gate == "predict":
                    traj["pin"].append(np.concatenate([msg["content"], (msg["valid"] & ~eye)[..., None], msg["meta"]], -1))
                if xi is not None:
                    traj["xi"].append(xi)
                    traj["mact"].append(mode.copy() if cfg["modes"] == "fixed" else target)
                    traj["mlogp"].append(mlogp)
                    traj["switch"].append(switch)
            # outage bookkeeping (receiver-local: steps since any arrival)
            outage = np.where(msg["arrived"].any(2), 0, outage + 1)
            if train:
                traj["state"].append(None)
        if train:
            # states are reconstructed from the stored truth (true reports), time and mode
            for t in range(T):
                rep_t = traj["truth"][t][:, 0]  # [B, S, d] (same for every receiver)
                extra = [np.full((B, 1), t / T, np.float32)]
                if self.env_name == "pp":
                    extra.insert(0, self._prey_state)
                elif hasattr(env, "extra_state"):
                    extra.insert(0, xs_hist[t])
                traj["state"][t] = np.concatenate([rep_t.reshape(B, -1)] + extra + [traj["mode"][t]], 1)
        stats["n_steps"] = T * B
        stats.update(env.metrics(stats["ep_rew"], stats["ep_cost"], stats["ep_coll"]))
        return traj, stats

    def _beta_check(self, msg, own):
        """Consistency checks of the classical Beta-reputation baseline (benchmark-specific)."""
        c, p, meta = msg["content"], msg["prev"], msg["meta"]
        gap = meta[..., 2] > 0.5
        if hasattr(self.env, "beta_check"):
            return self.env.beta_check(c, p, gap, own)
        if self.env_name == "tj":
            x6, y6 = c[..., 1] * 6, c[..., 2] * 6
            integral = (np.abs(x6 - np.rint(x6)) < 0.05) & (np.abs(y6 - np.rint(y6)) < 0.05)
            on_road = (np.abs(x6 - 3) < 0.05) | (np.abs(y6 - 3) < 0.05) | (c[..., 0] < 0.5)
            moved = (np.abs(c[..., 1] - p[..., 1]) + np.abs(c[..., 2] - p[..., 2])) * 6
            temporal = gap | (moved <= 1.05) | (c[..., 0] < 0.5) | (p[..., 0] < 0.5)
            return integral & on_road & temporal
        g = float(self.env.G - 1)
        x, y = c[..., 0] * g, c[..., 1] * g
        integral = (np.abs(x - np.rint(x)) < 0.05) & (np.abs(y - np.rint(y)) < 0.05)
        moved = np.maximum(np.abs(c[..., 0] - p[..., 0]), np.abs(c[..., 1] - p[..., 1])) * g
        temporal = gap | (moved <= 1.05)
        own_seen = own[:, :, None, 2] > 0.5
        claim = c[..., 2] > 0.5
        agree = (np.abs(c[..., 3] - own[:, :, None, 3]) + np.abs(c[..., 4] - own[:, :, None, 4])) < 0.05
        prey_ok = ~(own_seen & claim) | agree
        return integral & temporal & prey_ok

    def _ricor_gate(self, msg, feat, obs, content, valid, mode, h_ch, B, N):
        n, cfg = self.nets, self.cfg
        meta = torch.tensor(msg["meta"].reshape(-1, 3))
        h_ch = n.gru(meta, h_ch)
        ft = torch.tensor(feat)
        if cfg["split"]:
            p_ch = torch.sigmoid(n.ch_out(torch.cat([h_ch, meta], -1))[:, 0] / self.T_ch).view(B, N, N)
            ev = F.softplus(n.cred(ft))
        else:
            p_ch = torch.ones(B, N, N)
            ev = F.softplus(n.joint_ev(torch.cat([ft, torch.tensor(msg["meta"])], -1)))
        a_, b_ = beta_from_evidence(ev[..., 0], ev[..., 1])
        r_bar, var = beta_mean_var(a_, b_)
        if self.T_cr != 1.0:
            r_bar = torch.sigmoid(torch.logit(r_bar.clamp(1e-6, 1 - 1e-6)) / self.T_cr)
        sig = var.sqrt()
        rho_bar, rho_low = reliability(p_ch, r_bar, sig, cfg["lam_u"], split=True, uncertainty=cfg["unc"])
        vt = torch.tensor(valid)
        w0 = torch.sigmoid((rho_low - HP["tau0"]) / HP["Tg"]) * vt
        psi = torch.zeros(B, N, N)
        if cfg["kappa"] > 0 and self.env.has_cost:
            M = B * N
            mode1h = torch.tensor(np.repeat(np.eye(N_MODES, dtype=np.float32)[mode], N, 0))
            ob = torch.tensor(obs.reshape(M, -1))
            ct = torch.tensor(content.reshape(M, N, -1))
            w0f = w0.reshape(M, N)
            vf = vt.reshape(M, N)
            reps = N + 1
            W = w0f[None].repeat(reps, 1, 1)
            idx = torch.arange(N)
            W[1 + idx, :, idx] = 0.0
            lg = n.actor(
                ob.repeat(reps, 1), ct.repeat(reps, 1, 1), W.reshape(reps * M, N), vf.repeat(reps, 1),
                mode1h.repeat(reps, 1),
            ).view(reps, M, -1)
            kl = categorical_kl(lg[0][None].expand(N, -1, -1), lg[1:])  # [S, M]
            qc = n.QC(ob).view(M, self.env.n_actions, HP["n_quant"])
            tail = (torch.softmax(lg[0], -1) * cvar_quantiles(qc, HP["alpha"])).sum(-1)  # [M]
            psi = decision_sensitivity(kl.T, tail[:, None]).view(B, N, N)
        w, _ = gate_weights(rho_low, psi, HP["tau0"], cfg["kappa"], HP["Tg"])
        return (w * vt).numpy().astype(np.float32), rho_bar.numpy(), rho_low.numpy(), sig.numpy(), psi.numpy(), h_ch

    def _xi(self, rho_low, psi, sigma, valid, amask, outage, since, mode):
        B = valid.shape[0]
        v = valid & amask[:, :, None]
        cnt = np.maximum(v.sum((1, 2)), 1)
        mean_r = np.where(v, rho_low, 0).sum((1, 2)) / cnt
        min_r = np.where(v, rho_low, 1.0).min((1, 2))
        max_p = np.where(v, psi, 0).max((1, 2))
        mean_s = np.where(v, sigma, 0).sum((1, 2)) / cnt
        am = np.maximum(amask.sum(1), 1)
        out = np.where(amask, outage, 0).sum(1) / am / HP["L"]
        xi = np.stack([mean_r, min_r, max_p, mean_s, out, np.minimum(since, 10) / HP["H"]], 1)
        return np.concatenate([xi, np.eye(N_MODES)[mode]], 1).astype(np.float32)

    def _fixed_rule(self, rho_low, valid, amask, outage, mode, good_run):
        v = valid & amask[:, :, None]
        min_r = np.where(v, rho_low, 1.0).min((1, 2))
        am = np.maximum(amask.sum(1), 1)
        out = np.where(amask, outage, 0).sum(1) / am
        low = min_r < 0.5
        good_run = np.where(low, 0, good_run + 1)
        target = np.where(out > HP["L"], 2, np.where(low, 1, np.where(good_run >= HP["H"], 0, mode)))
        return target, good_run

    # ---------------------------------------------------------------- update
    def update(self, traj, stats, frac):
        n, cfg, env = self.nets, self.cfg, self.env
        T = env.T
        B = traj["obs"][0].shape[0]
        N, d = env.N, env.d_r
        S = lambda k: torch.tensor(np.stack(traj[k]))  # noqa: E731
        obs, content, w, valid, mode = S("obs"), S("content"), S("w"), S("valid"), S("mode")
        act, act_exec, logp, mask = S("act").long(), S("act_exec").long(), S("logp"), S("mask")
        state = S("state").float()
        scale = 0.1 if self.env_name == "tj" else 1.0
        rew_a = S("rew") * scale  # per-agent rewards [T, B, N]
        cost_a = S("cost")
        rew, cost = rew_a.sum(-1), cost_a.sum(-1)
        g, lam_g = HP["gamma"], HP["gae"]
        # per-agent centralized critics: global state + own observation + agent index
        X = torch.cat([state[:, :, None, :].expand(T, B, N, state.shape[-1]), obs,
                       torch.eye(N)[None, None].expand(T, B, N, N)], -1)
        with torch.no_grad():
            v = n.V(X)[..., 0]
            vc = n.VC(X)[..., 0]

        def gae(r, vv):
            adv = torch.zeros_like(r)
            last = torch.zeros_like(r[0])
            for t in reversed(range(T)):
                nv = vv[t + 1] if t + 1 < T else torch.zeros_like(last)
                delta = r[t] + g * nv - vv[t]
                last = delta + g * lam_g * last
                adv[t] = last
            return adv, adv + vv

        adv_r, ret_r = gae(rew_a, v)
        adv_c, ret_c = gae(cost_a, vc)
        lam = self.lam if env.has_cost else 0.0
        adv = (adv_r - lam * adv_c) / (1.0 + lam)
        # cost-to-go per agent (Monte Carlo) for the quantile critic
        ctg = torch.zeros_like(cost_a)
        run = torch.zeros(B, N)
        for t in reversed(range(T)):
            run = cost_a[t] + g * run
            ctg[t] = run
        # flatten active agent-steps
        m = mask.reshape(-1)
        A_ag = adv.reshape(-1)[m]
        A_ag = (A_ag - A_ag.mean()) / (A_ag.std() + 1e-8)
        fl = lambda x, *s: x.reshape(T * B * N, *s)[m]  # noqa: E731
        ob_f, ct_f = fl(obs, env.obs_dim), fl(content, N, d)
        w_f, v_f = fl(w, N), fl(valid, N)
        md_f = mode[:, :, None, :].expand(T, B, N, N_MODES).reshape(-1, N_MODES)[m]
        a_f, ae_f, lp_f, ctg_f = act.reshape(-1)[m], act_exec.reshape(-1)[m], logp.reshape(-1)[m], ctg.reshape(-1)[m]
        n_s = int(m.sum())
        sel = cfg["modes"] == "learned"
        if sel:
            xi = S("xi")
            mact, mlogp, sw = S("mact").long(), S("mlogp"), S("switch").float()
            with torch.no_grad():
                vs = n.Vsel(xi)[..., 0]
            r_mu = rew - HP["c_sw"] * sw - lam * cost * scale
            adv_m, ret_m = gae(r_mu, vs)
            adv_m = adv_m.reshape(-1)
            adv_m = (adv_m - adv_m.mean()) / (adv_m.std() + 1e-8)
            xi_f, ma_f, ml_f, rm_f = xi.reshape(-1, XI_DIM), mact.reshape(-1), mlogp.reshape(-1), ret_m.reshape(-1)
        st_f, rr_f, rc_f = fl(X, X.shape[-1]), fl(ret_r), fl(ret_c)
        nq = HP["n_quant"]
        taus = (torch.arange(nq, dtype=torch.float32) + 0.5) / nq
        for _ in range(HP["epochs"]):
            perm = torch.randperm(n_s)
            permc = torch.randperm(T * B)
            mb = max(1, n_s // HP["minibatches"])
            mbc = max(1, (T * B) // HP["minibatches"])
            for k in range(HP["minibatches"]):
                ix = perm[k * mb:(k + 1) * mb]
                lg = n.actor(ob_f[ix], ct_f[ix], w_f[ix], v_f[ix], md_f[ix])
                lpn = torch.log_softmax(lg, -1)
                newlp = lpn.gather(1, a_f[ix, None])[:, 0]
                ratio = (newlp - lp_f[ix]).exp()
                aa = A_ag[ix]
                pl = -torch.min(ratio * aa, ratio.clamp(1 - HP["clip"], 1 + HP["clip"]) * aa).mean()
                ent = -(lpn.exp() * lpn).sum(-1).mean()
                loss_a = pl - HP["ent"] * ent
                ixc = permc[k * mbc:(k + 1) * mbc]
                if sel:
                    lgm = torch.log_softmax(n.sel(xi_f[ixc]), -1)
                    rm = (lgm.gather(1, ma_f[ixc, None])[:, 0] - ml_f[ixc]).exp()
                    am = adv_m[ixc]
                    loss_a = loss_a - torch.min(rm * am, rm.clamp(1 - HP["clip"], 1 + HP["clip"]) * am).mean() \
                        - HP["ent"] * (-(lgm.exp() * lgm).sum(-1).mean())
                self.opt_actor.zero_grad()
                loss_a.backward()
                nn.utils.clip_grad_norm_(list(n.actor.parameters()) + list(n.sel.parameters()), HP["max_grad"])
                self.opt_actor.step()
                # critics
                lv = F.mse_loss(n.V(st_f[ix])[:, 0], rr_f[ix]) + F.mse_loss(n.VC(st_f[ix])[:, 0], rc_f[ix])
                qc = n.QC(ob_f[ix]).view(-1, env.n_actions, nq)
                qa = qc.gather(1, ae_f[ix, None, None].expand(-1, 1, nq))[:, 0]
                u = ctg_f[ix, None] - qa
                hub = F.smooth_l1_loss(qa, ctg_f[ix, None].expand_as(qa), reduction="none", beta=0.1)
                lq = (torch.abs(taus - (u.detach() < 0).float()) * hub).mean()
                loss_c = 0.5 * lv + 0.5 * lq
                if sel:
                    loss_c = loss_c + 0.5 * F.mse_loss(n.Vsel(xi_f[ixc])[:, 0], rm_f[ixc])
                self.opt_critic.zero_grad()
                loss_c.backward()
                nn.utils.clip_grad_norm_(list(n.V.parameters()) + list(n.VC.parameters()) + list(n.QC.parameters())
                                         + list(n.Vsel.parameters()), HP["max_grad"])
                self.opt_critic.step()
        # reliability heads / predictor (Eq. 12), detached from the policy loss
        self._update_rel(traj, frac)
        # Lagrange multiplier (Eq. 14)
        if env.has_cost:
            ec = np.sort(stats["ep_cost"])[::-1]
            k = max(1, int(math.ceil((1 - HP["alpha"]) * len(ec))))
            cvar = float(ec[:k].mean())
            self.lam = float(np.clip(self.lam + HP["eta_lam"] * (cvar - HP["budget"]), 0, HP["lam_max"]))

    def _update_rel(self, traj, frac):
        n, cfg = self.nets, self.cfg
        gate = cfg["gate"]
        if gate not in ("ricor", "joint", "predict"):
            return
        T = self.env.T
        meta = torch.tensor(np.stack(traj["meta"]))  # [T,B,N,N,3]
        rv = torch.tensor(np.stack(traj["relvalid"]))
        ych = torch.tensor(np.stack(traj["y_ch"])).float()
        ycr = torch.tensor(np.stack(traj["y_cr"])).float()
        if gate == "predict":
            pin = torch.tensor(np.stack(traj["pin"]))
            truth = torch.tensor(np.stack(traj["truth"]))
            sh = pin.shape
            for _ in range(HP["rel_steps"]):
                h = torch.zeros(sh[1] * sh[2] * sh[3], 64)
                outs = []
                for t in range(T):
                    h = n.pred_gru(pin[t].reshape(-1, sh[-1]), h)
                    outs.append(n.pred_out(h))
                pred = torch.stack(outs).view(*truth.shape)
                loss = ((pred - truth) ** 2).sum(-1)[torch.ones_like(rv)].mean()
                self.opt_rel.zero_grad()
                loss.backward()
                self.opt_rel.step()
            return
        feat = torch.tensor(np.stack(traj["feat"]))
        bkl = HP["beta_kl_max"] * min(1.0, frac / 0.5)
        sh = meta.shape
        # Eq. (12) decomposes into a channel term (GRU over metadata sequences, full-batch
        # steps) and a content term (per-message heads, minibatch steps over held messages).
        if gate == "ricor" and cfg["split"]:
            for _ in range(HP["rel_steps"]):
                h = torch.zeros(sh[1] * sh[2] * sh[3], HP["gru_ch"])
                outs = []
                for t in range(T):
                    mt = meta[t].reshape(-1, 3)
                    h = n.gru(mt, h)
                    outs.append(n.ch_out(torch.cat([h, mt], -1))[:, 0])
                p_ch = torch.sigmoid(torch.stack(outs).view(*sh[:-1]))
                loss = ((ych - p_ch) ** 2)[rv].mean()
                self.opt_rel.zero_grad()
                loss.backward()
                self.opt_rel.step()
        f_v, m_v, yc_v, yr_v = feat[rv], meta[rv], ych[rv], ycr[rv]
        n_v = f_v.shape[0]
        mb = max(1, n_v // 4)
        for _ in range(4):
            perm = torch.randperm(n_v)
            for k in range(4):
                ix = perm[k * mb:(k + 1) * mb]
                if gate == "joint":
                    p = torch.sigmoid(n.joint(torch.cat([f_v[ix], m_v[ix]], -1))[:, 0])
                    loss = ((p - yc_v[ix] * yr_v[ix]) ** 2).mean()
                else:
                    if cfg["split"]:
                        ev = F.softplus(n.cred(f_v[ix]))
                        y = yr_v[ix]
                    else:
                        ev = F.softplus(n.joint_ev(torch.cat([f_v[ix], m_v[ix]], -1)))
                        y = yc_v[ix] * yr_v[ix]
                    a_, b_ = beta_from_evidence(ev[:, 0], ev[:, 1])
                    ones = torch.ones_like(y)
                    loss = reliability_loss(ones, ones, a_, b_, y, bkl)  # channel term vanishes here
                self.opt_rel.zero_grad()
                loss.backward()
                self.opt_rel.step()

    # ---------------------------------------------------------------- calibration
    def calibrate(self, specs_rngs):
        """Temperature scaling on validation episodes under compound faults (grid NLL)."""
        gate = self.cfg["gate"]
        if gate not in ("ricor", "joint"):
            return
        grid = np.exp(np.linspace(np.log(0.25), np.log(4.0), 41))
        rhos, ys = [], []
        self.T_ch, self.T_cr = 1.0, 1.0
        # collect raw scores
        logits_ch, logits_cr, y_ch_l, y_cr_l, y_j = [], [], [], [], []
        for spec, er, cr in specs_rngs:
            _, st, raw = self._collect_raw(spec, er, cr)
            logits_ch.append(raw[0]); logits_cr.append(raw[1]); y_ch_l.append(raw[2]); y_cr_l.append(raw[3])
        lc, lr = np.concatenate(logits_ch), np.concatenate(logits_cr)
        yc, yr = np.concatenate(y_ch_l), np.concatenate(y_cr_l)

        def nll(lg, y, T):
            p = 1 / (1 + np.exp(-lg / T))
            p = np.clip(p, 1e-6, 1 - 1e-6)
            return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()

        if gate == "joint":
            self.T_ch = float(min(grid, key=lambda T: nll(lc, yc * yr, T)))
        else:
            if self.cfg["split"]:
                self.T_ch = float(min(grid, key=lambda T: nll(lc, yc, T)))
                self.T_cr = float(min(grid, key=lambda T: nll(lr, yr, T)))
            else:
                self.T_cr = float(min(grid, key=lambda T: nll(lr, yc * yr, T)))

    def _collect_raw(self, spec, env_rng, ch_rng):
        """Roll out once (greedy) and record raw logits of the reliability heads."""
        traj, st = self.rollout(spec, env_rng, ch_rng, train=True, greedy=True, collect_rel=True)
        n = self.nets
        meta = torch.tensor(np.stack(traj["meta"]))
        feat = torch.tensor(np.stack(traj["feat"]))
        rv = np.stack(traj["relvalid"])
        with torch.no_grad():
            if self.cfg["gate"] == "joint":
                lc = n.joint(torch.cat([feat, meta], -1))[..., 0].numpy()
                lr = lc
            elif self.cfg["split"]:
                sh = meta.shape
                h = torch.zeros(sh[1] * sh[2] * sh[3], HP["gru_ch"])
                outs = []
                for t in range(self.env.T):
                    mt = meta[t].reshape(-1, 3)
                    h = n.gru(mt, h)
                    outs.append(n.ch_out(torch.cat([h, mt], -1))[:, 0])
                lc = torch.stack(outs).view(*sh[:-1]).numpy()
                ev = F.softplus(n.cred(feat))
                rb = (1 + ev[..., 0]) / (2 + ev.sum(-1))
                lr = torch.logit(rb.clamp(1e-6, 1 - 1e-6)).numpy()
            else:
                ev = F.softplus(n.joint_ev(torch.cat([feat, meta], -1)))
                rb = (1 + ev[..., 0]) / (2 + ev.sum(-1))
                lr = torch.logit(rb.clamp(1e-6, 1 - 1e-6)).numpy()
                lc = lr
        ych = np.stack(traj["y_ch"]).astype(float)
        ycr = np.stack(traj["y_cr"]).astype(float)
        return traj, st, (lc[rv], lr[rv], ych[rv], ycr[rv])
