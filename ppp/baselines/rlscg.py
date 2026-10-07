"""B3: RLSCG(S) (Wang & Khir 2026) -- a DQN picks the smoothing coefficient every iteration.

SHARED VERBATIM with the cutting-stock repo; problem data enter through the `stab_*`
adapter methods of the ColumnGeneration object.

pi_sep = alpha_t * pi_ref + (1 - alpha_t) * pi_out,  alpha_t in {0, 0.05, ..., 0.95}.
Reference SPR: the B2 predicted dual at the first smoothed iteration, then the standard
rule (Wentges incumbent, Neame's previous point until exact calls exist; smoothing.py).
Loop semantics are SmoothingLoop mode "fallback" (ppp/baselines/stabilized.py).

State = bipartite RMP graph + global features, as in the paper's table, with CVRP
substitutions (documented in the experiment setup):
  column (7): waste (Q - load)/Q, #customers / pool max, basic, tanh rc(pi_sep) and
              tanh rc(pi_out) at insertion (scaled by the mean singleton cost), age / t,
              basis flips / t
  row (9):    q_i/Q in place of the constant RHS 1, degree / max degree, current dual
              (pi_out) and the last 5 separation points (each / 2 d_0i, clipped), variance
              of those 5
  global (11): n/200, Q/sum q, tanh(t/100), last relative improvement, last action,
              ||pi_sep - pi_ref|| and ||pi_sep_t - pi_sep_{t-1}|| over ||pi_out||,
              mispricings / t, mean min rc of the last 5 rounds, mean relative improvement
              of the last 5 rounds, rounds without progress
Network: 3 message-passing rounds (row <- col, then col <- row), width 32, 2-layer ReLU
message MLPs, 1/sqrt(deg) normalisation, mean pooling + global MLP -> 64 -> 20 Q-values.
Reward: 300 * (z_prev - z) / |Z0| - 1 per decision, +10 on certified termination.
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ppp.baselines.smoothing import DualCenter
from ppp.baselines.stabilized import SmoothingLoop

ACTIONS = np.round(np.arange(20) * 0.05, 2)
COL_DIM, ROW_DIM, GLOB_DIM = 7, 9, 11


# ---- network ------------------------------------------------------------------------

def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o), nn.ReLU())


class QNet(nn.Module):
    def __init__(self, hidden=32, layers=3, n_actions=20):
        super().__init__()
        self.row_in = nn.Sequential(nn.Linear(ROW_DIM, hidden), nn.ReLU())
        self.col_in = nn.Sequential(nn.Linear(COL_DIM, hidden), nn.ReLU())
        self.c2r = nn.ModuleList([_mlp(hidden, hidden, hidden) for _ in range(layers)])
        self.r2c = nn.ModuleList([_mlp(hidden, hidden, hidden) for _ in range(layers)])
        self.upd_r = nn.ModuleList([nn.Linear(2 * hidden, hidden) for _ in range(layers)])
        self.upd_c = nn.ModuleList([nn.Linear(2 * hidden, hidden) for _ in range(layers)])
        self.glob = _mlp(GLOB_DIM, hidden, hidden)
        self.head = nn.Sequential(nn.Linear(2 * hidden, 2 * hidden), nn.ReLU(),
                                  nn.Linear(2 * hidden, n_actions))

    def forward(self, b):
        hr, hc = self.row_in(b["row_x"]), self.col_in(b["col_x"])
        er, ec, w = b["e_row"], b["e_col"], b["e_w"]
        deg_r = torch.zeros(hr.shape[0], device=hr.device).index_add_(0, er, w)
        deg_c = torch.zeros(hc.shape[0], device=hc.device).index_add_(0, ec, w)
        norm = (w / torch.sqrt(deg_r[er].clamp_min(1e-9) * deg_c[ec].clamp_min(1e-9)))[:, None]
        for l in range(len(self.c2r)):
            agg = torch.zeros_like(hr).index_add_(0, er, self.c2r[l](hc)[ec] * norm)
            hr = F.relu(self.upd_r[l](torch.cat([hr, agg], 1)))
            agg = torch.zeros_like(hc).index_add_(0, ec, self.r2c[l](hr)[er] * norm)
            hc = F.relu(self.upd_c[l](torch.cat([hc, agg], 1)))
        B = b["glob"].shape[0]
        pooled = torch.zeros(B, hr.shape[1], device=hr.device)
        pooled.index_add_(0, b["row_g"], hr).index_add_(0, b["col_g"], hc)
        cnt = torch.zeros(B, device=hr.device)
        cnt.index_add_(0, b["row_g"], torch.ones_like(b["row_g"], dtype=torch.float))
        cnt.index_add_(0, b["col_g"], torch.ones_like(b["col_g"], dtype=torch.float))
        h = torch.cat([pooled / cnt.clamp_min(1.0)[:, None], self.glob(b["glob"])], 1)
        return self.head(h)


def collate(states, device):
    rx, cx, er, ec, ew, rg, cg_, gl = [], [], [], [], [], [], [], []
    ro = co = 0
    for g, s in enumerate(states):
        n, P = s["row_x"].shape[0], s["col_x"].shape[0]
        rx.append(s["row_x"]); cx.append(s["col_x"]); gl.append(s["glob"])
        er.append(s["e_row"].astype(np.int64) + ro); ec.append(s["e_col"].astype(np.int64) + co)
        ew.append(s["e_w"]); rg.append(np.full(n, g)); cg_.append(np.full(P, g))
        ro += n; co += P
    t = lambda a, dt: torch.as_tensor(np.concatenate(a), dtype=dt, device=device)
    return {"row_x": t(rx, torch.float32), "col_x": t(cx, torch.float32),
            "e_row": t(er, torch.long), "e_col": t(ec, torch.long), "e_w": t(ew, torch.float32),
            "row_g": t(rg, torch.long), "col_g": t(cg_, torch.long),
            "glob": torch.as_tensor(np.stack(gl), dtype=torch.float32, device=device)}


# ---- DQN ----------------------------------------------------------------------------

class DQNAgent:
    """Replay + target network, as RLSCG (hyperparameters of the paper) on RLCG's code
    defaults for what the paper omits: replay capacity 2000, 5 gradient steps per
    environment step, hard target copy after each step's updates."""

    def __init__(self, device="cpu", lr=1e-3, batch=64, gamma=0.9, capacity=2000,
                 grad_steps=5, hidden=32, layers=3, seed=0):
        torch.manual_seed(seed)
        self.device = torch.device(device)
        self.net = QNet(hidden, layers).to(self.device)
        self.target = QNet(hidden, layers).to(self.device)
        self.target.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.batch, self.gamma, self.capacity = batch, gamma, capacity
        self.grad_steps = grad_steps
        self.buf, self.pos = [], 0
        self.rng = np.random.default_rng(seed)
        self.n_updates = 0
        self.cfg = dict(lr=lr, batch=batch, gamma=gamma, capacity=capacity,
                        grad_steps=grad_steps, hidden=hidden, layers=layers, seed=seed,
                        loss="huber", target_update="hard copy after each env step")

    @torch.no_grad()
    def q_values(self, state):
        self.net.eval()
        return self.net(collate([state], self.device))[0].cpu().numpy()

    def act(self, state, epsilon=0.0):
        if epsilon > 0 and self.rng.random() < epsilon:
            return int(self.rng.integers(len(ACTIONS)))
        return int(np.argmax(self.q_values(state)))

    def push(self, s, a, r, s2, done):
        tr = (s, a, float(r), s2, bool(done))
        if len(self.buf) < self.capacity:
            self.buf.append(tr)
        else:
            self.buf[self.pos] = tr
        self.pos = (self.pos + 1) % self.capacity

    def learn(self):
        if len(self.buf) < self.batch:
            return None
        self.net.train()
        loss_v = None
        for _ in range(self.grad_steps):
            idx = self.rng.choice(len(self.buf), self.batch, replace=False)
            tr = [self.buf[i] for i in idx]
            s = collate([t[0] for t in tr], self.device)
            a = torch.as_tensor([t[1] for t in tr], device=self.device)
            r = torch.as_tensor([t[2] for t in tr], dtype=torch.float32, device=self.device)
            d = torch.as_tensor([t[4] for t in tr], dtype=torch.float32, device=self.device)
            q = self.net(s).gather(1, a[:, None])[:, 0]
            with torch.no_grad():
                live = [t[3] for t in tr if not t[4]]
                nq = torch.zeros(self.batch, device=self.device)
                if live:
                    mask = d == 0
                    nq[mask] = self.target(collate(live, self.device)).max(1).values
                y = r + self.gamma * (1.0 - d) * nq
            loss = F.smooth_l1_loss(q, y)
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
            self.opt.step()
            self.n_updates += 1
            loss_v = float(loss)
        self.target.load_state_dict(self.net.state_dict())
        return loss_v

    def save(self, path, extra=None):
        torch.save({"state_dict": self.net.state_dict(), "cfg": self.cfg,
                    "extra": extra or {}}, path)


# ---- the CG loop ----------------------------------------------------------------------

class RLSCGLoop(SmoothingLoop):
    beta, eta, r_conv = 300.0, 1.0, 10.0

    def __init__(self, agent, init_ref=None, train=False, epsilon=0.0, force_action=None):
        super().__init__(DualCenter(init_ref=init_ref), mode="fallback")
        self.agent, self.train, self.epsilon = agent, bool(train), float(epsilon)
        self.force_action = None if force_action is None else int(force_action)
        self.model_secs = 0.0

    @classmethod
    def load(cls, ckpt, b2=None, force_action=None):
        torch.set_num_threads(1)
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        c = blob["cfg"]
        agent = DQNAgent("cpu", hidden=c["hidden"], layers=c["layers"])
        agent.net.load_state_dict(blob["state_dict"])
        ref = None
        if b2:
            from ppp.baselines.dual_predictor import SparseDualPredictor
            ref = SparseDualPredictor(b2)
        return cls(agent, init_ref=ref, force_action=force_action)

    # ---- bookkeeping ----------------------------------------------------------------
    def reset(self, cg):
        super().reset(cg)
        n = len(cg.stab_rhs())
        self.d0x2 = np.asarray(cg.stab_dual_scale(), dtype=float)
        self.rc_scale = float(self.d0x2.mean())
        self.row_size = np.asarray(cg.stab_row_size(), dtype=float)
        self.cols = 0
        self.ins = {}                      # master column index -> (rc_sep, rc_out, it)
        self.c_it, self.c_rcs, self.c_rco, self.c_waste, self.c_nnz = [], [], [], [], []
        self.c_flip, self.c_basis = np.zeros(0), np.zeros(0)
        self.e_row, self.e_col, self.e_w = [], [], []
        self.deg = np.zeros(n)
        self.sep_hist, self.z_hist, self.minrc_hist, self.imp_hist = [], [], [], []
        self.prev = None                   # (state, action, z) of the last decision
        self.z0 = None
        self.last_action = 0.0
        self.no_prog = 0
        self.ret = 0.0
        self.n_decisions = 0
        self._first_call = False
        self.cur_minrc = 0.0
        self.last_loss = None

    def after_add(self, cg, cols, new_idx, rc_sep, pi_sep, pi_out):
        base = cg.stab_n_cols() - len(new_idx)
        shift = np.asarray(pi_sep) - np.asarray(pi_out)
        for k, j in enumerate(new_idx):
            a = cg.stab_inc([cols[j]])[0]
            rs = float(rc_sep[j])
            self.ins[base + k] = (rs, rs + float(a @ shift), self.it)

    def _observe(self, cg, pi_sep, routes, rcs, comp, z):
        if self._first_call:
            self.cur_minrc = float(min(rcs)) if len(rcs) else 0.0
            self._first_call = False
        return super()._observe(cg, pi_sep, routes, rcs, comp, z)

    def _sync(self, cg):
        n_cols = cg.stab_n_cols()
        new_rows, new_cols, new_w = [], [], []
        for j in range(self.cols, n_cols):
            v = cg.stab_col(j)
            nz = np.nonzero(v)[0]
            new_rows.append(nz.astype(np.int32))
            new_cols.append(np.full(len(nz), j, dtype=np.int32))
            new_w.append(v[nz].astype(np.float32))
            self.deg[nz] += 1
            rs, ro, it = self.ins.pop(j, (0.0, 0.0, 0))
            self.c_it.append(it); self.c_rcs.append(rs); self.c_rco.append(ro)
            self.c_waste.append(cg.stab_col_waste(v)); self.c_nnz.append(len(nz))
        if new_rows:
            self.e_row.append(np.concatenate(new_rows)); self.e_col.append(np.concatenate(new_cols))
            self.e_w.append(np.concatenate(new_w))
            if len(self.e_row) > 1:        # keep one contiguous array
                self.e_row = [np.concatenate(self.e_row)]
                self.e_col = [np.concatenate(self.e_col)]
                self.e_w = [np.concatenate(self.e_w)]
            grow = n_cols - self.cols
            self.c_flip = np.concatenate([self.c_flip, np.zeros(grow)])
            self.c_basis = np.concatenate([self.c_basis, np.zeros(grow)])
        self.cols = n_cols

    def _state(self, cg, pi_out, z):
        self._sync(cg)
        P, t = self.cols, max(self.it, 1)
        basis = cg.stab_basis()
        self.c_flip += basis != self.c_basis
        self.c_basis = basis
        nnz = np.asarray(self.c_nnz, dtype=float)
        col_x = np.column_stack([
            np.clip(np.asarray(self.c_waste), -1, 1),
            nnz / max(nnz.max(), 1.0), basis,
            np.tanh(np.asarray(self.c_rcs) / self.rc_scale),
            np.tanh(np.asarray(self.c_rco) / self.rc_scale),
            np.clip((self.it - np.asarray(self.c_it)) / t, 0, 1),
            np.clip(self.c_flip / t, 0, 1)]).astype(np.float32)
        hist = self.sep_hist[-5:]
        hist = [pi_out] * (5 - len(hist)) + hist
        H = np.clip(np.stack(hist, 1) / self.d0x2[:, None], 0, 1)
        row_x = np.column_stack([
            self.row_size, self.deg / max(self.deg.max(), 1.0),
            np.clip(pi_out / self.d0x2, 0, 1), H, H.var(1) * 4.0]).astype(np.float32)
        nrm = max(float(np.linalg.norm(pi_out)), 1e-9)
        ref = self.center.pi_hat if self.center.pi_hat is not None else (
            self.center.prev[0] if self.center.prev is not None else pi_out)
        s_last = self.sep_hist[-1] if self.sep_hist else pi_out
        s_prev = self.sep_hist[-2] if len(self.sep_hist) > 1 else s_last
        z0 = abs(self.z0) if self.z0 else 1.0
        imp = self.imp_hist[-5:] or [0.0]
        glob = np.array([
            *cg.stab_size_features(), np.tanh(self.it / 100.0),
            np.tanh(10.0 * (self.imp_hist[-1] if self.imp_hist else 0.0)), self.last_action,
            np.tanh(np.linalg.norm(s_last - ref) / nrm), np.tanh(np.linalg.norm(s_last - s_prev) / nrm),
            np.clip(self.stats["n_mispricing"] / t, 0, 1),
            np.tanh(np.mean(self.minrc_hist[-5:] or [0.0]) / self.rc_scale),
            np.tanh(10.0 * float(np.mean(imp))), np.tanh(self.no_prog / 10.0)], dtype=np.float32)
        return {"row_x": row_x, "col_x": col_x, "glob": glob,
                "e_row": self.e_row[0] if self.e_row else np.zeros(0, np.int32),
                "e_col": self.e_col[0] if self.e_col else np.zeros(0, np.int32),
                "e_w": self.e_w[0] if self.e_w else np.zeros(0, np.float32)}

    def choose_alpha(self, cg, pi_out, z, pi_in):
        t0 = time.perf_counter()
        if self.z0 is None:
            self.z0 = z
        if self.sep_hist or self.prev is not None:
            self.minrc_hist.append(self.cur_minrc)
        s = self._state(cg, pi_out, z)
        if self.force_action is not None:
            a = self.force_action
        else:
            a = self.agent.act(s, self.epsilon if self.train else 0.0)
        if self.prev is not None:
            ps, pa, pz = self.prev
            imp = (pz - z) / max(abs(self.z0), 1e-9)
            r = self.beta * imp - self.eta
            self.ret += r
            if self.train:
                self.agent.push(ps, pa, r, s, False)
                self.last_loss = self.agent.learn()
        self.prev = (s, a, z)
        alpha = float(ACTIONS[a])
        if self.z_hist:
            imp = (self.z_hist[-1] - z) / max(abs(self.z0), 1e-9)
            self.imp_hist.append(imp)
            self.no_prog = 0 if imp > 1e-9 else self.no_prog + 1
        self.z_hist.append(z)
        self.last_action = alpha
        self.sep_hist.append(pi_out if (pi_in is None or alpha <= 0)
                             else alpha * pi_in + (1 - alpha) * pi_out)
        self.sep_hist = self.sep_hist[-6:]
        self.n_decisions += 1
        self._first_call = True
        dt = time.perf_counter() - t0
        self.model_secs += dt
        cg.stab_model_time(dt)
        return alpha

    def on_finish(self, cg, status, certified):
        if self.prev is not None:
            ps, pa, pz = self.prev
            z = cg.stab_objective() if status == "done" else pz
            r = self.beta * (pz - z) / max(abs(self.z0), 1e-9) - self.eta
            if status == "done" and certified:
                r += self.r_conv
            self.ret += r
            if self.train:
                self.agent.push(ps, pa, r, ps, True)
                self.last_loss = self.agent.learn()
        self.stats.update(n_decisions=self.n_decisions, ret=self.ret,
                          model_secs=self.model_secs,
                          n_bound_violations=self.center.n_bound_violations)
