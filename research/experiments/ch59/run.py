"""Pure-Python runner for the registered C59-RL-01 synthetic tabular study."""
import json, math, random
from pathlib import Path
OUT=Path(__file__).resolve().parent
NREP=24
GAMMA=.95; ALPHA=.08; EPISODES=100; STEPS=250; TEST=500; COST=.0005
TC=2.06866  # 95% two-sided t critical value, df=23
POSITIONS=(-1,0,1); SIGNALS=(-1,0,1)

def mean_ci(values):
    n=len(values); m=sum(values)/n
    sd=math.sqrt(sum((x-m)**2 for x in values)/(n-1))
    h=TC*sd/math.sqrt(n)
    return {"mean":m,"ci95":[m-h,m+h]}

def path(rng, n):
    regime=rng.choice((-1,1)); rows=[]
    for _ in range(n):
        if rng.random()>.94: regime=-regime
        u=rng.random()
        if u<.10: signal=0
        else: signal=regime if rng.random()<.80 else -regime
        ret=regime*.0012+rng.gauss(0,.008)
        rows.append((signal,ret))
    return rows

def train(seed):
    rng=random.Random(seed)
    q={(s,p,a):0.0 for s in SIGNALS for p in POSITIONS for a in POSITIONS}
    for ep in range(EPISODES):
        stream=path(rng,STEPS+1); position=0
        eps=1.0-(1.0-.05)*ep/max(1,EPISODES-1)
        for t,(signal,ret) in enumerate(stream[:-1]):
            state=(signal,position)
            if rng.random()<eps: action=rng.choice(POSITIONS)
            else:
                action=max(POSITIONS,key=lambda a:q[(signal,position,a)])
            reward=position*ret-COST*abs(action-position)
            next_signal=stream[t+1][0]
            target=reward+GAMMA*max(q[(next_signal,action,a)] for a in POSITIONS)
            q[(signal,position,action)]+=ALPHA*(target-q[(signal,position,action)])
            position=action
    return q

def evaluate(q, seed):
    stream=path(random.Random(seed),TEST)
    results={"q":[],"fixed":[],"zero":[]}; turnovers={k:0. for k in results}; trades={k:0 for k in results}
    positions={"q":0,"fixed":0,"zero":0}
    for signal,ret in stream:
        q_action=max(POSITIONS,key=lambda a:q[(signal,positions["q"],a)])
        actions={"q":q_action,"fixed":signal,"zero":0}
        for name,action in actions.items():
            old=positions[name]; turnover=abs(action-old); turnovers[name]+=turnover
            trades[name]+=int(action!=old)
            results[name].append(old*ret-COST*turnover)
            positions[name]=action
    for name,p in positions.items():
        results[name][-1]-=COST*abs(p); turnovers[name]+=abs(p); trades[name]+=int(p!=0)
    return {"mean_net_reward":{k:sum(v)/len(v) for k,v in results.items()},
            "cumulative_net_reward":{k:sum(v) for k,v in results.items()},
            "turnover_per_step":{k:v/TEST for k,v in turnovers.items()},"trade_count":trades}

rows=[]
for i in range(NREP):
    q=train(59000+i)
    ev=evaluate(q,69000+i)
    rows.append(ev)
metrics={}
for name in ("q","fixed","zero"):
    metrics[name+"_mean_reward"]=mean_ci([r["mean_net_reward"][name] for r in rows])
    metrics[name+"_cumulative_reward"]=mean_ci([r["cumulative_net_reward"][name] for r in rows])
    metrics[name+"_turnover"]=mean_ci([r["turnover_per_step"][name] for r in rows])
for a,b,key in [("q","fixed","q_minus_fixed_mean_reward"),("q","zero","q_minus_zero_mean_reward"),("q","fixed","q_minus_fixed_cumulative")]:
    field="cumulative_net_reward" if "cumulative" in key else "mean_net_reward"
    metrics[key]=mean_ci([r[field][a]-r[field][b] for r in rows])
obj={"experiment_id":"C59-RL-01","status":"executed","replications":NREP,"training_episodes":EPISODES,"training_steps_per_episode":STEPS,"test_steps":TEST,"transaction_cost_per_unit_turnover":COST,"metrics":metrics,"replication_metrics":rows}
(OUT/"results.json").write_text(json.dumps(obj,indent=2)+"\n")
print(json.dumps(metrics,indent=2))
