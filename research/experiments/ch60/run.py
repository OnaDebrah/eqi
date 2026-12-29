"""Pure-standard-library runner for C60-DRL-01. No market data are used."""
import json, math, random
from pathlib import Path

OUT = Path(__file__).resolve().parent
NREP, EPISODES, STEPS, TEST = 12, 40, 96, 500
COST, LR, ENTROPY = 0.0005, 0.0005, 0.005
GAMMA = 0.99
HIDDEN = 8
ACTIONS = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.5))
TCRIT = 2.200985  # two-sided 95% t critical value, df=11


def mean_ci(xs):
    n = len(xs); mean = sum(xs) / n
    sd = math.sqrt(sum((x-mean)**2 for x in xs) / (n-1))
    half = TCRIT * sd / math.sqrt(n)
    return {"mean": mean, "ci95": [mean-half, mean+half]}


def make_episode(rng, n, flip=0.04):
    regime = rng.choice((-1, 1)); out = []
    for _ in range(n):
        if rng.random() < flip: regime = -regime
        signal = regime if rng.random() < .80 else -regime
        ra = .0007 * regime + rng.gauss(0, .008)
        rb = -.0007 * regime + rng.gauss(0, .012)
        out.append((signal, (ra, rb)))
    return out


def init_net(rng):
    # tanh hidden layer, categorical logits
    w1 = [[rng.gauss(0, .12) for _ in range(4)] for _ in range(HIDDEN)]
    b1 = [0.0] * HIDDEN
    w2 = [[rng.gauss(0, .12) for _ in range(HIDDEN)] for _ in ACTIONS]
    b2 = [0.0] * len(ACTIONS)
    return [w1, b1, w2, b2]


def forward(net, x):
    w1, b1, w2, b2 = net
    h = [math.tanh(b1[j] + sum(w1[j][k]*x[k] for k in range(4))) for j in range(HIDDEN)]
    logits = [b2[a] + sum(w2[a][j]*h[j] for j in range(HIDDEN)) for a in range(len(ACTIONS))]
    m = max(logits); ex = [math.exp(z-m) for z in logits]; den = sum(ex)
    p = [v/den for v in ex]
    return h, p


def state(signal, old):
    return [float(signal), old[0], old[1], 1.0]


def train(seed):
    rng = random.Random(seed); net = init_net(rng); baseline = 0.0; seen = 0
    for _ep in range(EPISODES):
        stream = make_episode(rng, STEPS)
        old = (0.0, 0.0); records = []; rewards = []
        for signal, returns in stream:
            x = state(signal, old); h, p = forward(net, x)
            u = rng.random(); action = next((i for i,prob in enumerate(p) if (u:=u-prob) < 0), len(p)-1)
            target = ACTIONS[action]
            turnover = abs(target[0]-old[0]) + abs(target[1]-old[1])
            reward = target[0]*returns[0] + target[1]*returns[1] - COST*turnover
            records.append((x, h, p, action)); rewards.append(reward*1000.0)
            old = target
        # Liquidate at episode end under the same linear cost convention.
        rewards[-1] -= COST*(abs(old[0])+abs(old[1]))*1000.0
        returns_to_go = [0.0]*len(rewards); g = 0.0
        for t in range(len(rewards)-1, -1, -1):
            g = rewards[t] + GAMMA*g; returns_to_go[t] = g
        ep_mean = sum(returns_to_go)/len(returns_to_go)
        baseline = ep_mean if seen == 0 else .95*baseline + .05*ep_mean
        seen += 1
        grad = [[[0.0]*4 for _ in range(HIDDEN)], [0.0]*HIDDEN,
                [[0.0]*HIDDEN for _ in ACTIONS], [0.0]*len(ACTIONS)]
        for (x,h,p,a), gret in zip(records, returns_to_go):
            adv = max(-20.0, min(20.0, gret-baseline))
            # Entropy derivative with respect to softmax logits.
            ent = -sum(pi*math.log(max(pi, 1e-12)) for pi in p)
            dz = [adv*((1.0 if j == a else 0.0)-p[j]) + ENTROPY*(-p[j]*(math.log(max(p[j],1e-12))+ent))
                  for j in range(len(ACTIONS))]
            dh = [sum(dz[aidx]*net[2][aidx][j] for aidx in range(len(ACTIONS))) for j in range(HIDDEN)]
            for aidx in range(len(ACTIONS)):
                grad[3][aidx] += dz[aidx]
                for j in range(HIDDEN): grad[2][aidx][j] += dz[aidx]*h[j]
            for j in range(HIDDEN):
                dp = dh[j]*(1.0-h[j]*h[j]); grad[1][j] += dp
                for k in range(4): grad[0][j][k] += dp*x[k]
        scale = LR/len(records)
        norm = math.sqrt(sum(v*v for mat in (grad[0], grad[2]) for row in mat for v in row)
                         + sum(v*v for arr in (grad[1], grad[3]) for v in arr))
        clip = min(1.0, 1.0/max(norm, 1e-12)); scale *= clip
        for j in range(HIDDEN):
            net[1][j] += scale*grad[1][j]
            for k in range(4): net[0][j][k] += scale*grad[0][j][k]
        for aidx in range(len(ACTIONS)):
            net[3][aidx] += scale*grad[3][aidx]
            for j in range(HIDDEN): net[2][aidx][j] += scale*grad[2][aidx][j]
    return net


def moments(rows):
    n=len(rows); ma=sum(x[0] for x in rows)/n; mb=sum(x[1] for x in rows)/n
    va=sum((x[0]-ma)**2 for x in rows)/(n-1); vb=sum((x[1]-mb)**2 for x in rows)/(n-1)
    cov=sum((x[0]-ma)*(x[1]-mb) for x in rows)/(n-1)
    return (ma,mb), ((va,cov),(cov,vb))


def inv_vol_weights(cov):
    sa=math.sqrt(max(cov[0][0],1e-12)); sb=math.sqrt(max(cov[1][1],1e-12))
    wa=(1/sa)/(1/sa+1/sb); return (wa,1-wa)


def score_action(w, old, mu, cov, risk=2.0):
    turnover=abs(w[0]-old[0])+abs(w[1]-old[1])
    variance=w[0]**2*cov[0][0]+2*w[0]*w[1]*cov[0][1]+w[1]**2*cov[1][1]
    return w[0]*mu[0]+w[1]*mu[1]-.5*risk*variance-COST*turnover


def baseline_parameters(seed):
    rows=[]
    for j in range(12): rows.extend(make_episode(random.Random(seed+j), STEPS))
    returns=[r for _,r in rows]; mu,cov=moments(returns)
    by={-1:[],1:[]}
    for sig,r in rows: by[sig].append(r)
    cond={s:moments(by[s])[0] for s in (-1,1)}
    # Simple zero-mean shrinkage in the static Markowitz estimate.
    shrunk=(.25*mu[0],.25*mu[1])
    mv=max(ACTIONS,key=lambda w:score_action(w,(0.0,0.0),shrunk,cov))
    return mu,cov,cond,mv,inv_vol_weights(cov)


def evaluate(agent, seed, flip):
    mu,cov,cond,mv,iv=baseline_parameters(seed+10000)
    stream=make_episode(random.Random(seed),TEST,flip)
    names=("agent","equal","inverse_vol","markowitz","mpc")
    old={n:(0.0,0.0) for n in names}; rewards={n:[] for n in names}; turnovers={n:0.0 for n in names}
    risky={n:0.0 for n in names}; equity={n:1.0 for n in names}; peak={n:1.0 for n in names}; mdd={n:0.0 for n in names}
    for sig,ret in stream:
        _,p=forward(agent,state(sig,old["agent"]))
        action=max(range(len(p)),key=lambda i:p[i]); wa=ACTIONS[action]
        target={"agent":wa,"equal":(.5,.5),"inverse_vol":iv,"markowitz":mv}
        mpc_action=max(ACTIONS,key=lambda w:score_action(w,old["mpc"],cond[sig],cov))
        target["mpc"]=mpc_action
        for name,w in target.items():
            tv=abs(w[0]-old[name][0])+abs(w[1]-old[name][1]); turnovers[name]+=tv
            net=w[0]*ret[0]+w[1]*ret[1]-COST*tv
            rewards[name].append(net); risky[name]+=(w[0]+w[1]); old[name]=w
            equity[name]*=max(1e-9,1+net); peak[name]=max(peak[name],equity[name])
            mdd[name]=max(mdd[name],1-equity[name]/peak[name])
    for name in names:
        tv=abs(old[name][0])+abs(old[name][1]); turnovers[name]+=tv
        rewards[name][-1]-=COST*tv
    return {"mean_net_return":{n:sum(rewards[n])/TEST for n in names},
            "cumulative_net_return":{n:sum(rewards[n]) for n in names},
            "turnover_per_step":{n:turnovers[n]/TEST for n in names},
            "risky_exposure":{n:risky[n]/TEST for n in names},"max_drawdown":mdd}


rows=[]
for i in range(NREP):
    agent=train(60000+i)
    standard=evaluate(agent,70000+i,.04)
    stress=evaluate(agent,80000+i,.15)
    rows.append({"standard":standard,"stress":stress})

names=("agent","equal","inverse_vol","markowitz","mpc")
metrics={}
for n in names:
    metrics[n+"_mean_net_return"]=mean_ci([r["standard"]["mean_net_return"][n] for r in rows])
    metrics[n+"_turnover"]=mean_ci([r["standard"]["turnover_per_step"][n] for r in rows])
    metrics[n+"_max_drawdown"]=mean_ci([r["standard"]["max_drawdown"][n] for r in rows])
metrics["agent_minus_mpc_standard"]=mean_ci([r["standard"]["mean_net_return"]["agent"]-r["standard"]["mean_net_return"]["mpc"] for r in rows])
metrics["agent_minus_mpc_stress"]=mean_ci([r["stress"]["mean_net_return"]["agent"]-r["stress"]["mean_net_return"]["mpc"] for r in rows])
obj={"experiment_id":"C60-DRL-01","status":"executed","replications":NREP,
     "train_episodes":EPISODES,"steps_per_episode":STEPS,"test_steps":TEST,
     "cost_per_dollar_turnover":COST,"metrics":metrics,"replication_metrics":rows}
(OUT/"results.json").write_text(json.dumps(obj,indent=2)+"\n")
print(json.dumps(metrics,indent=2))
