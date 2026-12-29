"""Replicated comparisons of measured macro and statistical factors."""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from evoquant.factors import factor_fit
from evoquant.matrix import pca

ROOT = Path(__file__).resolve().parent
CASES = [
 ("A calibrated two-factor economy",120,20,0.,0.,1.,0.,0.),
 ("More training observations",480,20,0.,0.,1.,0.,0.),
 ("A broader asset cross section",120,80,0.,0.,1.,0.,0.),
 ("Moderately noisy macro measurements",120,20,.5,0.,1.,0.,0.),
 ("Severely noisy macro measurements",120,20,2.,0.,1.,0.,0.),
 ("Residual co-movement",120,20,0.,.5,1.,0.,0.),
 ("Co-movement with more assets",120,80,0.,.5,1.,0.,0.),
 ("A weak second common factor",120,20,0.,0.,.2,0.,0.),
 ("Weak risk and noisy measurements",120,20,.5,0.,.2,0.,0.),
 ("A changed evaluation exposure",120,20,0.,0.,1.,.5,0.),
 ("Mean deviations outside factor span",120,20,0.,0.,1.,0.,.3),
 ("Long history with noisy measurements",480,20,.5,0.,1.,0.,0.)]
METHODS = ["One macro", "Two macro", "PCA two"]

def run():
    output=[]
    case_text=[]
    for cell,(title,t,n,noise,rho,strength,shift,alpha) in enumerate(CASES):
        theta=2*np.pi*np.arange(n)/n
        b=np.column_stack((1+.4*np.cos(theta),np.sin(theta)))
        bt=b.copy()
        bt[:,1]+=shift*np.cos(2*theta)
        premium=np.array([.4,.2])
        deviation=alpha*np.cos(2*theta)
        mu=b@premium+deviation
        mut=bt@premium+deviation
        c=np.diag([4.,strength**2])
        d=4*((1-rho)*np.eye(n)+rho*np.ones((n,n)))
        truth=bt@c@bt.T+d
        for replication in range(40):
            rng=np.random.default_rng(16000+cell*100+replication)
            f=rng.normal(size=(t+240,2))*[2,strength]
            e=2*(np.sqrt(1-rho)*rng.normal(size=(t+240,n))
                 +np.sqrt(rho)*rng.normal(size=(t+240,1)))
            y=f[:t]@b.T+mu+e[:t]
            yt=f[t:]@bt.T+mut+e[t:]
            z=f+noise*rng.normal(size=f.shape)
            for method in METHODS:
                if method.startswith("One") or method.startswith("Two"):
                    k=1 if method.startswith("One") else 2
                    intercept,loading,res=factor_fit(z[:t,:k],y)
                    prediction=intercept+z[t:,:k]@loading.T
                    covariance=loading@np.atleast_2d(np.cov(z[:t,:k],rowvar=False))@loading.T
                else:
                    eigen,loading=pca(y,2)
                    centered=y-y.mean(axis=0)
                    res=centered-centered@loading@loading.T
                    prediction=y.mean(axis=0)+(yt-y.mean(axis=0))@loading@loading.T
                    covariance=loading@np.diag(eigen)@loading.T
                covariance+=np.diag(np.var(res,axis=0,ddof=1))
                prices=np.linalg.lstsq(loading,y.mean(axis=0),rcond=None)[0]
                implied=loading@prices
                rmse=np.sqrt(np.mean((yt-prediction)**2))
                mean_error=np.sqrt(np.mean((mut-implied)**2))
                risk_error=np.linalg.norm(covariance-truth,"fro")/np.linalg.norm(truth,"fro")
                output.append((cell+1,replication,method,rmse,mean_error,risk_error))
        subset=[r for r in output if r[0]==cell+1]
        lines=[r"\subsection{"+title+"}",
               f"Training observations {t}, assets {n}, macro noise scale {noise:g}, residual correlation {rho:g}. The second-factor standard deviation is {strength:g}; exposure shift is {shift:g} and pricing deviation amplitude is {alpha:g}.",
               r"\begin{center}\small\begin{tabular}{lrrr}\toprule Method & Reconstruction & Mean error & Risk error\\\midrule"]
        for method in METHODS:
            v=np.array([r[3:] for r in subset if r[2]==method])
            lines.append(method+" & "+" & ".join(f"{m:.3f} ({s:.3f})" for m,s in zip(v.mean(axis=0),v.std(axis=0,ddof=1)/np.sqrt(40)))+r"\\")
        lines.extend([r"\bottomrule\end{tabular}\end{center}",
            "Entries are means over forty independent replications. Parentheses give Monte Carlo standard errors. Reconstruction and mean error are monthly percentage points; risk error is dimensionless.",
            r"\begin{figure}[htbp]\centering\includegraphics[width=.94\linewidth]{../research/experiments/ch16/case"+str(cell+1)+r".pdf}\caption{Replication distributions for the specified design. The center line is the median; the box spans the middle half.}\end{figure}"])
        fig,axes=plt.subplots(1,2,figsize=(5.4,2.4),layout="constrained")
        for ax,index,label in zip(axes,[4,5],["Population mean error (%)","Relative covariance error"]):
            ax.boxplot([[r[index] for r in subset if r[2]==method] for method in METHODS],
                       tick_labels=["One","Two","PCA"],showfliers=False)
            ax.set_ylabel(label)
            ax.spines[["top","right"]].set_visible(False)
        fig.savefig(ROOT/f"case{cell+1}.pdf",metadata={"CreationDate":None,"ModDate":None})
        plt.close(fig)
        case_text.append("\n".join(lines))
    with (ROOT/"replications.csv").open("w",newline="") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(["case","replication","method","reconstruction","mean_error","risk_error"])
        writer.writerows(output)
    (ROOT/"cases.tex").write_text("\n".join(case_text)+"\n")

if __name__=="__main__":
    run()
