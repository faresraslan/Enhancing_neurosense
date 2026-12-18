"""
wsn_sim.py - Round-based WSN simulator for NeuroSense-style secure/energy-aware routing.

Re-implementation from the paper's description (the authors did not release code), plus the
extensions proposed in the presentation:
  (1) Trust / risk estimation from OBSERVABLE behaviour (instead of ground-truth attack labels)
  (2) Adaptive multi-objective reward weights (alpha_t, beta_t) + latency term (lambda)

Node 0 is the sink. All other nodes are sensors.
"""
from dataclasses import dataclass
import numpy as np

# feature column indices of a (candidate next-hop, protection) row
F_E, F_LQ, F_RISK, F_DS, F_PROG, F_HOP, F_LOAD, F_SINK, F_CONF, F_DROP, F_TRAF, F_VIOL, F_P = range(13)
N_FEAT = 13
BIG = 10 ** 6
NONE, SINGLE, DDOS, DECEPTION = 0, 1, 2, 3


@dataclass
class Config:
    # --- topology / energy (paper: 500x500 m, 100-500 nodes, 50 m range, 50 J, 512 bits) ---
    n_nodes: int = 40          # sensors (sink excluded)
    area: float = 150.0        # m. Paper uses 500; with 50 m range that is too sparse for <=200 nodes
    comm_range: float = 50.0
    init_energy: float = 0.02  # J. Scaled down so nodes actually die in a short simulation (paper: 50 J)
    packet_bits: int = 512
    rounds: int = 40
    ttl: int = 12
    max_cand: int = 8
    # --- radio model, Eq.(1): first-order radio ---
    e_elec: float = 50e-9      # J/bit
    e_amp: float = 100e-12     # J/bit/m^2
    e_idle: float = 1e-6       # J per round
    # --- protection level (modelling assumption: costs energy, mitigates malicious dropping) ---
    prot_energy_factor: float = 0.25
    prot_mitigation: float = 0.5
    max_retries: int = 2
    node_capacity: int = 12    # packets a node can handle per round before congestion
    base_delay_ms: float = 5.0
    # --- attacks (paper: 10 targeted nodes, 5 s per event) ---
    attack_type: str = "mixed"  # none | single | ddos | deception | mixed
    attack_frac: float = 0.1
    attack_len: int = 5
    attack_period: int = 8
    p_mal_drop: float = 0.9
    ddos_flood: int = 25
    # --- observation / trust model ---
    obs_window: int = 3        # window for the oracle "recent attack" indicator
    p_watch: float = 0.85      # probability a neighbour overhears a genuine forward
    trust_w: tuple = (0.5, 0.1, 0.2, 0.2)  # drop, delay, traffic, trust-violation
    trust_lr: float = 0.3
    trust_forget: float = 0.9
    n_observers: int = 3       # extra neighbours that overhear a hop (passive evidence)
    probe_frac: float = 0.25   # fraction of sensors that send a probe packet per round (active evidence)
    conf_scale: float = 6.0
    label_miss: float = 0.4    # imperfect IDS: probability an attacked node is NOT flagged in a round
    label_fa: float = 0.03     # imperfect IDS: probability an honest node IS flagged in a round
    risk_thr: float = 0.25
    # --- reward shaping ---
    kappa: float = 0.3         # progress shaping
    delivery_bonus: float = 1.0
    energy_cost: float = 0.3   # per-hop energy cost (in units of a reference hop energy)
    fail_penalty: float = 1.0  # lost packet (missing end-to-end ack)
    beta_min: float = 0.2
    beta_max: float = 0.7


_KIND = {"single": SINGLE, "ddos": DDOS, "deception": DECEPTION}


class WSN:
    def __init__(self, cfg: Config, seed: int):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.rng_lbl = np.random.default_rng(seed + 987654321)
        n = cfg.n_nodes + 1
        self.N = n
        pos = self.rng.uniform(0, cfg.area, (n, 2))
        pos[0] = [cfg.area / 2, cfg.area / 2]
        self.dist = np.sqrt(((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1))
        self.adj = (self.dist <= cfg.comm_range) & ~np.eye(n, dtype=bool)
        self.lq = np.clip(1 - 0.4 * (self.dist / cfg.comm_range) ** 2, 0.5, 1.0)
        self.energy = np.full(n, cfg.init_energy)
        self.energy[0] = np.inf
        self.alive = np.ones(n, bool)
        self.spent_tx = np.zeros(n)
        self.attacked = np.zeros(n, bool)
        self.kind = np.zeros(n, int)
        self.left = np.zeros(n, int)
        self.hist = np.zeros((cfg.obs_window, n))
        self.hist_noisy = np.zeros((cfg.obs_window, n))
        self.load = np.zeros(n)
        # trust state
        self.t_drop = np.zeros(n)
        self.t_delay = np.zeros(n)
        self.t_traffic = np.zeros(n)
        self.t_viol = np.zeros(n)
        self.evid = np.zeros(n)
        self.passive = False
        self.risk = np.zeros(n)
        self.round = 0
        self.first_death = None
        self.det = dict(tp=0, fp=0, fn=0, tn=0)
        self.lost_src = set()
        self.dirty = True
        self.hop_cnt = np.full(n, BIG)
        self.recompute_hops()

    # ---------------------------------------------------------------- topology
    def recompute_hops(self):
        hop = np.full(self.N, BIG)
        hop[0] = 0
        frontier = [0]
        while frontier:
            nxt = []
            for u in frontier:
                for v in np.nonzero(self.adj[u] & self.alive)[0]:
                    if hop[v] > hop[u] + 1:
                        hop[v] = hop[u] + 1
                        nxt.append(v)
            frontier = nxt
        self.hop_cnt = hop
        self.dirty = False

    def sources(self):
        ok = np.nonzero(self.alive & (self.hop_cnt < BIG))[0]
        ok = ok[ok != 0]
        return self.rng.permutation(ok)

    def candidates(self, i, visited):
        if self.dirty:
            self.recompute_hops()
        nb = [j for j in np.nonzero(self.adj[i] & self.alive)[0] if j not in visited]
        if not nb:
            return []
        h = self.hop_cnt
        good = [j for j in nb if h[j] <= h[i] and h[j] < BIG]
        cand = good if good else [j for j in nb if h[j] < BIG]
        cand.sort(key=lambda j: (h[j], self.dist[j, 0]))
        return cand[: self.cfg.max_cand]

    # ---------------------------------------------------------------- observations
    def adv_energy(self):
        e = np.clip(self.energy / self.cfg.init_energy, 0, 1)
        e[0] = 1.0
        e = np.where(self.attacked & (self.kind == DECEPTION), 1.0, e)  # deception: fake "I'm full"
        return e

    def oracle_risk(self):
        """Paper's setting: ground-truth recent-attack indicator within an observation window."""
        return self.hist.mean(0)

    def noisy_risk(self):
        """NeuroSense fed by an imperfect IDS (misses and false alarms) instead of perfect labels."""
        return self.hist_noisy.mean(0)

    def features(self, i, cands, risk_vec, use_conf=False, use_raw=False):
        c = self.cfg
        js = np.array(cands)
        decept = self.attacked[js] & (self.kind[js] == DECEPTION)
        f = np.zeros((len(js), N_FEAT), np.float32)
        f[:, F_E] = self.adv_energy()[js]
        f[:, F_LQ] = np.where(decept, 1.0, self.lq[i, js])  # deceivers advertise perfect links
        f[:, F_RISK] = risk_vec[js]
        f[:, F_DS] = self.dist[js, 0] / c.area
        f[:, F_PROG] = np.clip((self.dist[i, 0] - self.dist[js, 0]) / c.comm_range, -1, 1)
        f[:, F_HOP] = np.clip((self.hop_cnt[i] - self.hop_cnt[js]) / 3.0, -1, 1)
        f[:, F_LOAD] = np.clip(self.load[js] / c.node_capacity, 0, 3)
        f[:, F_SINK] = (js == 0)
        if use_conf:
            f[:, F_CONF] = np.clip(self.evid[js] / c.conf_scale, 0, 1)
        if use_raw:
            f[:, F_DROP] = self.t_drop[js]
            f[:, F_TRAF] = self.t_traffic[js]
            f[:, F_VIOL] = self.t_viol[js]
        return f

    # ---------------------------------------------------------------- round control
    def start_round(self):
        c = self.cfg
        self.round += 1
        # attack schedule
        self.left[self.attacked] -= 1
        expired = self.attacked & (self.left <= 0)
        self.attacked[expired] = False
        self.kind[expired] = NONE
        if c.attack_type != "none" and (self.round - 1) % c.attack_period == 0:
            kind = c.attack_type
            if kind == "mixed":
                kind = self.rng.choice(["single", "ddos", "deception"])
            k = 1 if kind == "single" else max(1, int(round(c.attack_frac * c.n_nodes)))
            pool = np.nonzero(self.alive & (self.hop_cnt < BIG) & ~self.attacked)[0]
            pool = pool[pool != 0]
            if len(pool):
                idx = self.rng.choice(pool, size=min(k, len(pool)), replace=False)
                self.attacked[idx] = True
                self.kind[idx] = _KIND[kind]
                self.left[idx] = c.attack_len
        self.hist = np.vstack([self.hist[1:], self.attacked.astype(float)[None]])
        u = self.rng_lbl.random(self.N)  # separate stream so label noise never alters other methods' episodes
        flag = np.where(self.attacked, u >= c.label_miss, u < c.label_fa).astype(float)
        flag[0] = 0.0
        self.hist_noisy = np.vstack([self.hist_noisy[1:], flag[None]])
        # per-round energy / load
        self.load[:] = 0
        fl = self.attacked & (self.kind == DDOS)
        self.load[fl] = c.ddos_flood
        self.energy[fl] -= c.ddos_flood * c.packet_bits * c.e_elec
        self.energy[1:] -= c.e_idle
        self._check_deaths(range(1, self.N))

    def _check_deaths(self, nodes):
        for n in nodes:
            if n != 0 and self.alive[n] and self.energy[n] <= 0:
                self.alive[n] = False
                self.dirty = True
                if self.first_death is None:
                    self.first_death = self.round

    def end_round(self):
        c = self.cfg
        sens = self.alive.copy()
        sens[0] = False
        adj_a = (self.adj & self.alive[None, :]).astype(float)
        deg = np.maximum(adj_a.sum(1), 1)
        nb_mean = adj_a @ self.load / deg
        anom = np.clip((self.load - nb_mean) / c.node_capacity, 0, 1)
        self.t_traffic = 0.5 * self.t_traffic + 0.5 * anom
        e_est = 1 - self.spent_tx / c.init_energy  # observers only overhear TX -> upper bound
        self.t_viol = np.clip((self.adv_energy() - e_est) * 3, 0, 1)
        self.t_drop *= c.trust_forget
        self.evid *= c.trust_forget
        self.t_delay *= c.trust_forget
        w = c.trust_w
        r = w[0] * self.t_drop + w[1] * self.t_delay + w[2] * self.t_traffic + w[3] * self.t_viol
        self.risk = np.clip(r, 0, 1)
        self.risk[0] = 0
        flagged = self.risk > c.risk_thr
        truth = self.attacked
        self.det["tp"] += int((flagged & truth & sens).sum())
        self.det["fp"] += int((flagged & ~truth & sens).sum())
        self.det["fn"] += int((~flagged & truth & sens).sum())
        self.det["tn"] += int((~flagged & ~truth & sens).sum())

    def adaptive_weights(self):
        """alpha_t + beta_t = 1; beta grows with estimated attack intensity, alpha with energy scarcity."""
        c = self.cfg
        s = self.alive.copy()
        s[0] = False
        if not s.any():
            return 0.6, 0.4
        frac = ((self.risk > c.risk_thr) & s).sum() / s.sum()
        intensity = min(1.0, frac / 0.15)
        beta = c.beta_min + (c.beta_max - c.beta_min) * intensity
        alpha = (1 - beta) * (1 + 0.5 * (1 - (self.energy[s] / c.init_energy).mean()))
        tot = alpha + beta
        return alpha / tot, beta / tot

    # ---------------------------------------------------------------- one hop
    def hop(self, i, j, p, src):
        c = self.cfg
        bits = c.packet_bits
        d = self.dist[i, j]
        etx = bits * (c.e_elec + c.e_amp * d * d) * (1 + c.prot_energy_factor * p)
        erx = bits * c.e_elec
        E = delay = 0.0
        link_ok = False
        for _ in range(c.max_retries + 1):
            E += etx
            delay += c.base_delay_ms
            if self.rng.random() < self.lq[i, j]:
                link_ok = True
                break
        self.energy[i] -= E
        self.spent_tx[i] += E
        forwarded, by_attacker = True, False
        qdelay = 0.0
        if j != 0:
            self.load[j] += 1
            qdelay = 2.0 * self.load[j] / c.node_capacity
            delay += qdelay
        if p:
            delay += 1.0
        if link_ok and j != 0:
            self.energy[j] -= erx
            E += erx
            if self.attacked[j] and self.kind[j] in (SINGLE, DECEPTION):
                pm = c.p_mal_drop * (1 - c.prot_mitigation * p)
                if self.rng.random() < pm:
                    forwarded, by_attacker = False, True
            if forwarded:
                over = max(0.0, self.load[j] - c.node_capacity)
                if self.rng.random() < min(0.6, 0.05 * over):
                    forwarded = False
            # watchdog evidence: i's own observation + (optionally) other neighbours that overhear j
            def observe():
                return (forwarded and self.rng.random() < c.p_watch) or ((not forwarded) and self.rng.random() < 0.05)
            obs = [observe()]
            if self.passive:
                near = np.nonzero(self.adj[i] & self.adj[j] & self.alive)[0]
                near = near[(near != 0) & (near != i) & (near != j)]
                if len(near):
                    near = self.rng.choice(near, size=min(c.n_observers, len(near)), replace=False)
                    obs += [observe() for _ in near]
            frac_drop = 1.0 - float(np.mean(obs))
            lr = 1 - (1 - c.trust_lr) ** len(obs)
            self.t_drop[j] = (1 - lr) * self.t_drop[j] + lr * frac_drop
            self.t_delay[j] = (1 - c.trust_lr) * self.t_delay[j] + c.trust_lr * min(1.0, qdelay / 10.0)
            self.evid[j] += len(obs)
        if by_attacker and src >= 0:
            self.lost_src.add(int(src))
        success = link_ok and forwarded
        self._check_deaths((i, j))
        return dict(success=success, energy=E, delay=delay, by_attacker=by_attacker)

    def probe(self):
        """Active evidence: some sensors send a probe packet through a random neighbour (costs real energy)."""
        for i in np.nonzero(self.alive)[0]:
            if i == 0 or self.rng.random() >= self.cfg.probe_frac:
                continue
            nb = np.nonzero(self.adj[i] & self.alive)[0]
            nb = nb[nb != 0]
            if len(nb) and self.alive[i]:
                self.hop(int(i), int(self.rng.choice(nb)), 0, -1)

    def total_energy(self):
        return float(np.clip(self.cfg.init_energy - self.energy[1:], 0, self.cfg.init_energy).sum())


# ====================================================================== episode runner
def run_episode(cfg: Config, seed: int, spec: dict, agent=None, learn=False):
    """spec: kind ('rl'|'heur'), risk ('oracle'|'est'), adaptive (bool), lam (float), fn (heuristic)."""
    env = WSN(cfg, seed)
    env.passive = bool(spec.get("passive"))
    use_conf = bool(spec.get("conf"))
    use_raw = bool(spec.get("raw"))
    mc = cfg.max_cand
    e_ref = cfg.packet_bits * (2 * cfg.e_elec + cfg.e_amp * (cfg.comm_range / 2) ** 2)
    gen = deliv = hops = hops_att = 0
    dsum = 0.0
    for _ in range(cfg.rounds):
        env.start_round()
        if spec.get("probe"):
            env.probe()
        alpha, beta = env.adaptive_weights() if spec.get("adaptive") else (0.6, 0.4)
        lam = spec.get("lam", 0.0)
        for src in env.sources():
            if not env.alive[src]:
                continue
            gen += 1
            visited, i, tdelay, ok = {int(src)}, int(src), 0.0, False
            path_E, ideal_hops = 0.0, max(1, int(env.hop_cnt[src]))
            cands = env.candidates(i, visited)
            for step in range(cfg.ttl):
                if not env.alive[i] or not cands:
                    break
                rv = env.oracle_risk() if spec["risk"] == "oracle" else (env.noisy_risk() if spec["risk"] == "noisy" else env.risk)
                f0 = env.features(i, cands, rv, use_conf, use_raw)
                if spec["kind"] == "rl":
                    rows, mask = agent.expand(f0)
                    idx = agent.act(rows, mask, greedy=not learn)
                    k, p, x = idx % mc, idx // mc, rows[idx]
                else:
                    k, p = spec["fn"](f0)
                j = cands[k]
                res = env.hop(i, j, p, src)
                hops += 1
                hops_att += int(j != 0 and env.attacked[j])
                tdelay += res["delay"]
                path_E += res["energy"]
                succ = res["success"]
                reached = succ and j == 0
                visited.add(int(j))
                ncands = env.candidates(j, visited) if (succ and j != 0 and env.alive[j]) else []
                if spec["kind"] == "rl" and learn:
                    # Energy-efficiency term E_eff = delivered throughput / energy, credited when the packet is
                    # delivered (path energy relative to an ideal shortest-hop path) + a small per-hop energy cost.
                    # (A positive reward on EVERY hop makes the agent prefer long paths, so it is not used.)
                    eeff = min(2.0, ideal_hops * e_ref / path_E) if reached else 0.0
                    prog = float(f0[k, F_PROG]) if succ else 0.0
                    r = alpha * (cfg.kappa * prog - cfg.energy_cost * res["energy"] / e_ref
                                 + (cfg.delivery_bonus + eeff) * float(reached)
                                 - cfg.fail_penalty * float(not succ)) \
                        - beta * float(rv[j]) - lam * res["delay"] / (4 * cfg.base_delay_ms)
                    if ncands and step + 1 < cfg.ttl:
                        nf = env.features(j, ncands, rv, use_conf, use_raw)
                        nrows, nmask = agent.expand(nf)
                        agent.store(x, r, nrows, nmask, 0.0)
                    else:
                        agent.store(x, r, np.zeros_like(rows), np.zeros_like(mask), 1.0)
                    agent.maybe_learn()
                if reached:
                    ok = True
                    break
                if not succ:
                    break
                i, cands = int(j), ncands
            if ok:
                deliv += 1
                dsum += tdelay
        env.end_round()
    d = env.det
    pos, neg = d["tp"] + d["fn"], d["fp"] + d["tn"]
    return dict(
        pdr=deliv / max(gen, 1),
        energy=env.total_energy(),
        delay_ms=dsum / max(deliv, 1),
        fnd=float(env.first_death if env.first_death is not None else cfg.rounds + 1),
        alive_frac=float(env.alive[1:].mean()),
        exposure=hops_att / max(hops, 1),
        affected=float(len(env.lost_src)),
        dr=d["tp"] / pos if pos else np.nan,
        fpr=d["fp"] / neg if neg else np.nan,
        fnr=d["fn"] / pos if pos else np.nan,
    )


# ====================================================================== non-learning baselines
def min_hop(f):
    return int(np.argmax(f[:, F_HOP] * 10 + f[:, F_LQ] + f[:, F_PROG])), 0


def energy_aware(f):
    best = f[:, F_HOP] == f[:, F_HOP].max()
    sc = np.where(best, f[:, F_E], -1)
    return int(np.argmax(sc)), 0


def trust_greedy(f):
    sc = 0.5 * f[:, F_HOP] + (1 - f[:, F_RISK]) * f[:, F_E] * f[:, F_LQ]
    k = int(np.argmax(sc))
    return k, int(f[k, F_RISK] > 0.2)
