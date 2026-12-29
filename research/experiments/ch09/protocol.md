# Deterministic convergence protocol
E09-001: y'=-y, y(0)=1, T=1, n=10,20,40,80; absolute terminal error for Euler, midpoint, RK4.
E09-002: heat equation on [0,1], zero boundaries, sin(pi*x) initial state, T=.1, n=10,20,40; steps=n*n; theta=0, .5, 1. Compare max error to exp(-pi*pi*T)*sin(pi*x). Single discrete eigenmode, not a general PDE solver benchmark.
E09-003: Black-Scholes call S=100, K=80,100,120, T=.25,1, volatility=.15,.4, rate=.02; bracket [.001,3], start .3; compare bisection, Newton and safeguarded Newton; residual tolerance 1e-10, max 100 iterations; report failures and absolute volatility errors. No random data or timing claims.
