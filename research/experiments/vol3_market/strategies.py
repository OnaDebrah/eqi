"""Volume III market tests: rules, weights and statistics. See protocol.md.

W[:, t] is always set from data up to month t and earns month t + 1.
"""
import importlib.util, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, HERE.parent / path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
    return module


V2 = load_module("vol2_strategies", "vol2_market/strategies.py")
C72 = load_module("ch72_autonomy", "ch72/run_autonomy_benchmark.py")
V1 = V2.V1
from evoquant.nn.baseline import LSTMForecaster  # noqa: E402
from evoquant.strategies.momentum import quantile_weights, ts_scores, xs_scores  # noqa: E402

COST, SEED, N = 1e-3, 20261228, 49
FIRST, TRAIN, VALID = 35, 120, 60          # first month with features; least training; validation months
SEEDS, EPOCHS, PATIENCE = 3, 60, 7
START = {"C55-MKT-02": 202101, "C56-MKT-02": 201901, "C57-MKT-02": 201801, "C58-MKT-02": 201801, "C59-MKT-02": 200201,
         "C60-MKT-02": 201801, "C63-MKT-02": 201701, "C69-MKT-02": 201501, "C72-MKT-02": 201501}


# --- networks: a model is (parameters, forward, gradients) ------------------------------------
class Adam:
    def __init__(self, params, rate):
        self.p, self.rate, self.t = params, rate, 0
        self.m = [np.zeros_like(a) for a in params]; self.v = [np.zeros_like(a) for a in params]

    def step(self, grads):
        self.t += 1; size = np.sqrt(sum(float((g * g).sum()) for g in grads)); shrink = min(1.0, 1.0 / max(size, 1e-12))
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            g = g * shrink; m += .1 * (g - m); v += .001 * (g * g - v)
            p -= self.rate * (m / (1 - .9 ** self.t)) / (np.sqrt(v / (1 - .999 ** self.t)) + 1e-8)


def mlp_init(seed, features, hidden=16):
    g = np.random.default_rng(seed)
    return [g.normal(0, np.sqrt(2 / features), (features, hidden)), np.zeros(hidden), g.normal(0, np.sqrt(2 / hidden), hidden), np.zeros(1)]


def mlp_forward(x, p):
    return np.maximum(x @ p[0] + p[1], 0) @ p[2] + p[3]


def mlp_gradients(x, y, p, decay=2e-4):
    h = np.maximum(x @ p[0] + p[1], 0); d = 2 * (h @ p[2] + p[3] - y) / len(y); back = d[:, None] * p[2] * (h > 0)
    return [x.T @ back + 2 * decay * p[0], back.sum(0), h.T @ d + 2 * decay * p[2], np.array([d.sum()])]


def position_code(length, width):
    at, i = np.arange(length)[:, None], np.arange(width)[None]; angle = at * 10000. ** (-2 * (i // 2) / width)
    return np.where(i % 2 == 0, np.sin(angle), np.cos(angle))


def attention_init(seed, channels, width=8):
    g = np.random.default_rng(seed)
    return [g.normal(0, 1 / np.sqrt(channels), (channels, width))] + [g.normal(0, 1 / np.sqrt(width), (width, width)) for _ in range(3)] + \
        [g.normal(0, .05, width), np.zeros(1)]


def attention_pass(x, p):
    embed, wq, wk, wv, out, bias = p; width = embed.shape[1]
    h = x @ embed + position_code(x.shape[1], width); q, k, v = h[:, -1] @ wq, h @ wk, h @ wv
    s = np.einsum("blk,bk->bl", k, q) / np.sqrt(width); a = np.exp(s - s.max(1, keepdims=True)); a /= a.sum(1, keepdims=True)
    c = np.einsum("bl,blk->bk", a, v)
    return c @ out + bias, h, q, k, v, a, c


def attention_forward(x, p):
    return attention_pass(x, p)[0]


def attention_gradients(x, y, p, decay=1e-4):
    f, h, q, k, v, a, c = attention_pass(x, p); _, wq, wk, wv, out, _ = p; r = np.sqrt(out.size)
    d = 2 * (f - y) / len(y); dc = d[:, None] * out; da = np.einsum("blk,bk->bl", v, dc); ds = a * (da - (a * da).sum(1, keepdims=True))
    dq = np.einsum("bl,blk->bk", ds, k) / r; dk = ds[:, :, None] * q[:, None] / r; dv = a[:, :, None] * dc[:, None]
    dh = dk @ wk.T + dv @ wv.T; dh[:, -1] += dq @ wq.T
    g = [np.einsum("blf,blh->fh", x, dh), h[:, -1].T @ dq, np.einsum("blh,blk->hk", h, dk), np.einsum("blh,blk->hk", h, dv), c.T @ d, np.array([d.sum()])]
    return [u + 2 * decay * w if j < 5 else u for j, (u, w) in enumerate(zip(g, p))]


def early_stopping(params, step, loss, epochs, patience):
    """Run step() until loss() has not improved for `patience` epochs; return the best parameters."""
    best, low, wait = [a.copy() for a in params], loss(), 0
    for _ in range(epochs):
        step(); now = loss()
        if now < low - 1e-9: best, low, wait = [a.copy() for a in params], now, 0
        else: wait += 1
        if wait >= patience: break
    return best


def split(X, y):
    cut = -VALID * N; scale = y[:cut].std()
    return X[:cut], y[:cut] / scale, X[cut:], y[cut:] / scale


def network(init, forward, gradients):
    def learner(X, y):
        a, b, av, bv = split(X, y); fits = []
        for s in range(SEEDS):
            p = init(SEED + s, X.shape[-1]); opt = Adam(p, 1e-3); g = np.random.default_rng(SEED + 100 + s)
            def epoch():
                order = g.permutation(len(b))
                for i in range(0, len(b), 5 * N):
                    j = order[i:i + 5 * N]; opt.step(gradients(a[j], b[j], p))
            fits.append(early_stopping(p, epoch, lambda: float(np.mean((forward(av, p) - bv) ** 2)), EPOCHS, PATIENCE))
        return lambda Z: np.mean([forward(Z, p) for p in fits], axis=0)
    return learner


mlp = network(mlp_init, mlp_forward, mlp_gradients)
attention = network(attention_init, attention_forward, attention_gradients)


def lstm(X, y):
    a, b, av, bv = split(X, y)
    fits = [LSTMForecaster(X.shape[-1], hidden=8, weight_decay=1e-3, seed=SEED + s).fit(a, b, av, bv, EPOCHS, PATIENCE, 5 * N, SEED + s) for s in range(SEEDS)]
    return lambda Z: np.mean([m.predict(Z) for m in fits], axis=0)


LEARNERS = {"mlp": mlp, "attention": attention, "lstm": lstm, "ridge": V2.ridge}
NETS = {"C56-MKT-02": "lstm", "C57-MKT-02": "attention", "C55-MKT-02": "mlp"}   # slowest first


# --- features -------------------------------------------------------------------------------
def sequences(R, length=12):
    """The last twelve months of returns, each month standardised across industries."""
    z = (R - R.mean(0)) / R.std(0); X = np.full((*R.shape, length, 1), np.nan)
    for t in range(length - 1, R.shape[1]):
        X[:, t, :, 0] = z[:, t - length + 1:t + 1]
    return X


def neighbours(R, X, window=60, count=5):
    """Average features of each industry's most correlated peers over the last 60 months."""
    out = np.full_like(X, np.nan)
    for t in range(window - 1, R.shape[1]):
        x = R[:, t - window + 1:t + 1]; c = np.corrcoef(x - x.mean(0)); np.fill_diagonal(c, -np.inf)
        A = np.zeros_like(c); np.put_along_axis(A, np.argsort(-c, axis=1, kind="stable")[:, :count], 1.0, axis=1)
        A = np.maximum(A, A.T); out[:, t] = A @ X[:, t] / A.sum(1)[:, None]
    return out


def refits(dates, first):
    """(first training month, decision month of the fit, last month it is used + 1): a new fit each December."""
    start = first + TRAIN; at = [start] + [t for t in range(start + 1, len(dates)) if dates[t] % 100 == 12]
    return [(first, a, b) for a, b in zip(at, at[1:] + [len(dates)])]


def segment(job):
    """Fit on months first..t-1, whose targets run through the decision month t, then forecast t..stop-1."""
    learner, Xt, yt, Z = job; model = LEARNERS[learner](np.moveaxis(Xt, 1, 0).reshape(-1, *Xt.shape[2:]), yt.T.reshape(-1))
    return np.array([model(Z[:, k]) for k in range(Z.shape[1])]).T


def segments(X, y, dates, learner, first=FIRST):
    return [(learner, X[:, a:t], y[:, a:t], X[:, t:stop]) for a, t, stop in refits(dates, first)]


def join(shape, first, parts):
    out = np.full(shape, np.nan); out[:, first + TRAIN:] = np.concatenate(list(parts), axis=1); return out


def walk_forward(X, y, dates, learner, first=FIRST):
    return join(y.shape, first, map(segment, segments(X, y, dates, learner, first)))


# --- reinforcement learning -----------------------------------------------------------------
def q_table(state, reward, episodes=500, length=120, discount=.95):
    """Tabular Q-learning. Actions: 0 bills, 1 market. State: signal tercile and current holding."""
    g = np.random.default_rng(SEED); Q = [[0.0, 0.0] for _ in range(6)]; seen = [[0, 0] for _ in range(6)]; n = len(reward)
    state, reward = [int(s) for s in state], [float(r) for r in reward]
    for e in range(episodes):
        explore = 1 - .95 * e / (episodes - 1); start = int(g.integers(0, max(n - length, 1))); hold = 0; stop = min(start + length, n)
        u = g.random((stop - start, 2))
        for i in range(start, stop):
            k = 2 * state[i] + hold; q = Q[k]
            a = int(u[i - start, 1] < .5) if u[i - start, 0] < explore else int(q[1] > q[0])
            target = a * reward[i] - COST * abs(a - hold)
            if i + 1 < stop: target += discount * max(Q[2 * state[i + 1] + a])
            seen[k][a] += 1; q[a] += (target - q[a]) / (1 + seen[k][a]) ** .7; hold = a
    return np.array(Q)


def q_trader(excess, dates, lookback=12):
    T = excess.size; W = np.full((1, T), np.nan); past = np.full(T, np.nan); table = None; hold = 0
    for t in range(lookback - 1, T): past[t] = np.prod(1 + excess[t - lookback + 1:t + 1]) - 1
    for t in range(lookback - 1 + TRAIN, T):
        if table is None or dates[t] % 100 == 12:
            known = past[lookback - 1:t]; cuts = np.quantile(known, (1 / 3, 2 / 3))
            table = q_table(np.searchsorted(cuts, known), excess[lookback:t + 1])
        q = table[2 * int(np.searchsorted(cuts, past[t])) + hold]; hold = int(q[1] > q[0]); W[0, t] = hold
    return W


def policy_weights(X, p):
    """One small network scores every industry; softmax turns scores into long-only weights."""
    h = np.tanh(X @ p[0] + p[1]); s = h @ p[2]; w = np.exp(s - s.max(0)); return w / w.sum(0), h


def policy_loss(X, r, p, grad=False, decay=1e-3):
    """Minus mean log growth after costs. X: industry, month, feature; r: next-month returns."""
    w, h = policy_weights(X, p); growth = 1 + (w * r).sum(0); move = np.diff(w, axis=1); T = r.shape[1]
    loss = -np.log(growth).mean() + COST * np.abs(move).sum() / T
    if not grad: return loss
    d = -r / growth / T; turn = COST * np.sign(move) / T; d[:, 1:] += turn; d[:, :-1] -= turn
    ds = w * (d - (w * d).sum(0)); back = ds[:, :, None] * p[2] * (1 - h * h)
    return [np.einsum("ntf,nth->fh", X, back) + 2 * decay * p[0], back.sum((0, 1)), np.einsum("nth,nt->h", h, ds) + 2 * decay * p[2]]


def policy(X, R, dates, first=FIRST):
    W = np.full_like(R, np.nan); fits = None
    for t in range(first + TRAIN, R.shape[1]):
        if fits is None or dates[t] % 100 == 12:
            a, b, c = first, t - VALID, t; x, r, xv, rv = X[:, a:b], R[:, a + 1:b + 1], X[:, b:c], R[:, b + 1:c + 1]; fits = []
            for s in range(SEEDS):
                g = np.random.default_rng(SEED + s); p = [g.normal(0, .3, (X.shape[2], 8)), np.zeros(8), g.normal(0, .1, 8)]; opt = Adam(p, 1e-2)
                fits.append(early_stopping(p, lambda: opt.step(policy_loss(x, r, p, True)), lambda: policy_loss(xv, rv, p), 300, 20))
        W[:, t] = np.mean([policy_weights(X[:, t:t + 1], p)[0][:, 0] for p in fits], axis=0)
    return W


# --- alpha search -----------------------------------------------------------------------------
OPS = {"+": np.add, "-": np.subtract, "*": np.multiply, "min": np.minimum, "max": np.maximum}


def random_formula(g, depth=3):
    if depth == 0 or g.random() < .3: return int(g.integers(5))
    return (list(OPS)[int(g.integers(len(OPS)))], random_formula(g, depth - 1), random_formula(g, depth - 1))


def value(f, X):
    return X[..., f] if isinstance(f, int) else OPS[f[0]](value(f[1], X), value(f[2], X))


def size(f):
    return 1 if isinstance(f, int) else 1 + size(f[1]) + size(f[2])


def formulas(count=500):
    """Drawn once from the seed, before any returns are seen. Both signs of every formula are tried."""
    g = np.random.default_rng(SEED); probe = np.random.default_rng(1).uniform(-.5, .5, (N, 5)); out, seen = [], set()
    while len(out) < count:
        f = random_formula(g); v = value(f, probe); key = tuple(np.round(v, 9))
        if v.std() > 1e-9 and key not in seen: seen.add(key); out.append(f)
    return out


def alpha_search(X, R, bill, dates, first=FIRST, count=250):
    books, nets, penalty = [], [], []
    for f in formulas(count):
        for sign in (1, -1):
            W = V2.sorted_book(sign * value(f, X)); x, tr = V2.account(W, R, bill)
            books.append(W); nets.append(x - COST * tr); penalty.append(.01 * size(f))
    nets, penalty = np.array(nets), np.array(penalty); out = np.full_like(R, np.nan); pick = None
    for t in range(first + TRAIN, R.shape[1]):
        if pick is None or dates[t] % 100 == 12:
            fit = V1.sharpe(nets[:, first + 1:t + 1 - VALID]) - penalty; best = np.argsort(-fit, kind="stable")[:20]
            pick = best[int(np.argmax(V1.sharpe(nets[best][:, t + 1 - VALID:t + 1])))]
        out[:, t] = books[pick][:, t]
    return out


# --- allocation across strategies -------------------------------------------------------------
def sleeves(R, X, bill):
    """One sleeve for each strategy chapter tested in Volume I: 25, 26, 27 and 29."""
    trend = ts_scores(R, 12); trend = np.where(np.isfinite(trend), np.maximum(trend, 0) / N, np.nan)
    W = np.stack([trend, V2.momentum(R), V2.sorted_book(-xs_scores(R, 1, 0)), V2.sorted_book(-X[:, :, 4])])
    P = np.array([x - COST * tr for x, tr in (V2.account(w, R, bill) for w in W)]).T
    return W, P


def allocate(P, first):
    """Capital shares by month for the three playbooks of Chapter 72 and for the selector."""
    base = C72.BASE; T = len(P); held = {m: np.full(4, .25) for m in (*base, "selector")}; shares = {m: np.full((T, 4), np.nan) for m in held}
    shadow = {m: [] for m in base}
    for t in range(first, T):
        for m in base:
            if t > first: shadow[m][-1] += float(held[m] @ P[t])
            new = C72.apply_turnover_limit(C72.requested_weights(m, P[t - 59:t + 1]), held[m])
            shadow[m].append(-COST * .5 * np.abs(new - held[m]).sum()); held[m] = new; shares[m][t] = new
        past = {m: np.array(shadow[m][:-1][-24:]) for m in base}
        choice = base[0] if t - first < 24 else max(base, key=lambda m: past[m].mean() - 2 * past[m].var(ddof=1))
        held["selector"] = C72.apply_turnover_limit(shares[choice][t], held["selector"]); shares["selector"][t] = held["selector"]
    return shares


# --- tests --------------------------------------------------------------------------------------
def net_inputs(name, z):
    X, y = V2.panel(z["R"]); return (X if name == "C55-MKT-02" else sequences(z["R"])), y


def build(name, z, forecast=None):
    """dates, returns, bills, strategy weights, benchmark weights or None."""
    R, d, bill = z["R"], z["d"], z["bill"]; bench = None
    if name == "C59-MKT-02":
        R = (z["mkt"] + z["mbill"])[None]; return z["md"], R, z["mbill"], q_trader(z["mkt"], z["md"]), np.ones_like(R)
    if name in NETS:
        W = V2.sorted_book(walk_forward(*net_inputs(name, z), d, NETS[name]) if forecast is None else forecast)
        return d, R, bill, W, bench
    X, y = V2.panel(R)
    if name == "C58-MKT-02":
        W = V2.sorted_book(walk_forward(np.concatenate([X, neighbours(R, X)], axis=2), y, d, "ridge", 59))
        bench = V2.sorted_book(walk_forward(X, y, d, "ridge", 59))
    elif name == "C60-MKT-02": W, bench = policy(X, R, d), np.full_like(R, 1 / N)
    elif name == "C63-MKT-02": W = alpha_search(X, R, bill, d)
    elif name in ("C69-MKT-02", "C72-MKT-02"):
        S, P = sleeves(R, X, bill); first = int(np.flatnonzero(np.isfinite(P).all(1))[0]) + 59; a = allocate(P, first)
        mix = lambda k: np.einsum("tk,knt->nt", a[k], S); W, bench = mix("ewma_adaptive" if name[:3] == "C69" else "selector"), mix("static_equal")
    else: raise KeyError(name)
    return d, R, bill, W, bench


def one(job):
    name, z, forecast = job; d, R, bill, W, bench = build(name, z, forecast)
    warm = int(np.flatnonzero(np.isfinite(W).all(0))[0]) + 1
    if bench is not None: bench = V2.blank(bench, warm - 1); B = V2.account(bench, R, bill)
    A = V2.account(W, R, bill); main = int(np.searchsorted(d, START[name]))
    if main >= d.size or d[main] != START[name] or main < warm or not np.isfinite(W[:, warm - 1:]).all():
        raise ValueError(f"{name}: main window unavailable")
    row = {}
    for label, i, stop in (("main", main, d.size), ("before", warm, main), ("all", warm, d.size)):
        if stop - i < 24: row[label] = None; continue
        x, tr = V2.window(W, A, i, stop); net = x - COST * tr
        part = {"from": int(d[i]), "to": int(d[stop - 1]), "months": int(x.size), "traded_per_year": float(tr.mean() * 12)}
        for bps in (0, 10, 25): part[f"net{bps}"] = V1.stats(x - bps / 1e4 * tr)
        if bench is None:
            part["t"], part["p"] = V1.nw_mean(net); part["primary"] = part["net10"]["mean"]
        else:
            bx, bt = V2.window(bench, B, i, stop)
            for bps in (0, 10, 25): part[f"benchmark{bps}"] = V1.stats(bx - bps / 1e4 * bt)
            part["benchmark_traded_per_year"] = float(bt.mean() * 12)
            part["primary"], part["p"] = V1.sharpe_test(net, bx - COST * bt)
        row[label] = part
    if name == "C59-MKT-02": row["mean_market_share_main"] = float(W[0, main - 1:-1].mean())
    return name, row


def evaluate(data, names=tuple(START), workers=7):
    z = V2.inputs(data); nets = [n for n in NETS if n in names]; rest = [n for n in names if n not in NETS]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:          # the yearly refits are independent of each other
            parts = {n: [pool.submit(segment, s) for s in reversed(segments(*net_inputs(n, z), z["d"], NETS[n]))] for n in nets}
            others = [pool.submit(one, (n, z, None)) for n in rest]
            forecast = {n: join(z["R"].shape, FIRST, [f.result() for f in reversed(p)]) for n, p in parts.items()}
            done = dict(f.result() for f in others)
        done |= dict(one((n, z, forecast[n])) for n in nets)
    else:
        done = dict(one((n, z, None)) for n in names)
    rows = {n: done[n] for n in names}
    for row, p in zip(rows.values(), V1.holm([r["main"]["p"] for r in rows.values()])):
        row["holm_p"] = float(p); v = row["main"]["primary"]
        row["verdict"] = "Not supported" if v <= 0 else "Supported" if p < .05 else "Positive, inconclusive"
    return rows
