"""Exact synthetic finite-horizon comparison. Python standard library only."""
from math import comb, log1p, sqrt
from pathlib import Path

CASES = [
 ("Even odds, calibrated edge", .55,.55,1,"The fixed fraction coincides with the growth optimum. Their entire wealth distributions should agree."),
 ("A stronger calibrated signal",.65,.65,1,"Higher accuracy increases the growth-optimal stake. A single loss can now trigger the drawdown barrier."),
 ("An overconfident forecast",.55,.65,1,"Only decision-time confidence changes relative to the first design. Compare growth and arithmetic wealth rankings."),
 ("An understated edge",.65,.55,1,"The opportunity is stronger than the allocator believes. Underinvestment has a measurable growth cost."),
 ("A fair game",.50,.50,1,"Cash is available at zero cost. Volatility targeting alone has no mechanism for recognizing a zero edge."),
 ("A false positive",.45,.60,1,"The sign of the edge is wrong. Fractional sizing reduces exposure but still compounds an unfavorable opportunity."),
 ("A missed opportunity",.60,.45,1,"The long-only constraint clips a negative recommended stake to zero. A fixed positive stake can outperform the forecast."),
 ("Rare wins at fair odds",.20,.20,4,"A four-unit net win requires only one success in five for arithmetic fairness. The skew changes the volatility target."),
 ("Rare wins with an edge",.24,.24,4,"An infrequent large payoff offsets frequent small losses. Count the wins required to recover initial capital."),
 ("Optimism about rare wins",.21,.30,4,"A nine-point probability error is large relative to the margin over break-even. Read log growth alongside mean wealth."),
 ("Frequent small wins",.85,.85,.25,"A loss consumes four times the return per unit stake earned by a win. Hit rate alone gives little guidance on sizing."),
 ("A misleading hit rate",.78,.85,.25,"More than three quarters of rounds are wins. Compare that probability with the price-implied break-even threshold."),
 ("A two-to-one market",.40,.40,2,"The odds change both the indifferent probability and the sensitivity of the stake to forecast error."),
 ("Optimism at two-to-one odds",.40,.50,2,"The payoff distribution stays fixed while forecast confidence increases by ten percentage points."),
 ("A binding exposure ceiling",.99,.99,1,"The unrestricted optimum exceeds the policy cap. Check the derivative at the boundary."),
 ("Underestimating the rare loss",.90,.99,1,"A positive edge survives the calibration error. A single unexpected loss can dominate several ordinary wins."),
 ("Just above break-even",.505,.505,1,"Compare the exposure selected by the volatility budget with the small stake supported by the expected reward."),
 ("A conservative long shot",.30,.22,4,"The payoff favors a larger exposure than the forecast selects. Compare fixed and forecast-driven stakes.")
]

def evaluate(p,b,f,n=12):
    growth=p*log1p(b*f)+(1-p)*log1p(-f)
    mean=(1+f*((1+b)*p-1))**n
    below=draw=mass=terminal=0.
    stack=[(0,1.,1.,1.,False)]
    while stack:
        t,w,peak,prob,hit=stack.pop()
        if t==n:
            mass+=prob
            terminal+=prob*w
            below+=prob*(w<1-1e-12)
            draw+=prob*hit
            continue
        for fac,pr in [(1+b*f,p),(1-f,1-p)]:
            v=w*fac
            stack.append((t+1,v,max(peak,v),prob*pr,hit or v<=.75*peak*(1+1e-12)))
    check=sum(comb(n,k)*p**k*(1-p)**(n-k) for k in range(n+1)
              if (1+b*f)**k*(1-f)**(n-k)<1-1e-12)
    assert abs(mass-1)<1e-11 and abs(check-below)<1e-11 and abs(terminal/mean-1)<1e-11
    return growth,mean,below,draw

def render(title,p,h,b,note):
    raw=max(0.,((1+b)*h-1)/b)
    fractions=[min(.95,raw),.5*min(.95,raw),.1,min(.95,.1/((1+b)*sqrt(h*(1-h))))]
    oracle=min(.95,max(0.,((1+b)*p-1)/b))
    out=[r'\subsection*{'+title+'}',note,'',
         r'\paragraph{Opportunity.} True win probability %.3f, forecast %.3f, net win odds %.2f. The break-even probability is %.4f.'%(p,h,b,1/(1+b)),
         'The arithmetic edge per unit staked is %.4f. The feasible oracle stake is %.4f.'%((1+b)*p-1,oracle),
         r'\begin{center}\small\begin{tabular}{lrrrrr}\toprule Policy & Stake & $g$ & $E[W_{12}]$ & $P_{-}$ & $P_D$\\\midrule']
    for name,f in zip(['Plug-in','Half','Fixed','Volatility'],fractions):
        g,m,l,d=evaluate(p,b,f)
        out.append(f'{name} & {f:.4f} & {g:.5f} & {m:.3f} & {l:.3f} & {d:.3f}'+r'\\')
    out.extend([r'\bottomrule\end{tabular}\end{center}',
                r'\paragraph{Terminal ledger.} Starting from one unit, terminal wealth depends on the number of wins. The selected counts below span the support. Probabilities use the true law.',
                r'\begin{center}\small\begin{tabular}{rrrrr}\toprule Wins & Probability & Plug-in wealth & Half wealth & Fixed wealth\\\midrule'])
    for k in (0,2,4,6,8,10,12):
        vals=[(1+b*f)**k*(1-f)**(12-k) for f in fractions[:3]]
        out.append(f'{k} & {comb(12,k)*p**k*(1-p)**(12-k):.5f} & '+' & '.join(f'{v:.4g}' for v in vals)+r'\\')
    out.extend([r'\bottomrule\end{tabular}\end{center}',r'\paragraph{Loss sequence.}'])
    for name,f in zip(['Plug-in','Half'],fractions):
        out.append(f'{name} sizing retains {(1-f)**3:.3f} units after three initial losses. Recovering the starting balance then requires a gain of {100*((1-f)**-3-1):.2f} percent.')
    return '\n'.join(out)

if __name__=='__main__':
    Path(__file__).with_name('cases.tex').write_text('\n\\clearpage\n'.join(render(*c) for c in CASES)+'\n')
