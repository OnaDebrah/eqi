"""Reproduce the registered regional proxy tests from the manifest archives."""
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from evoquant.capm import market_fit, rolling_betas

ROOT = Path(__file__).resolve().parent
MONTHS = [f"{year}{month:02d}" for year in range(1991,2025) for month in range(1,13)]
PANELS = {"United States": ("F-F_Research_Data_Factors","10_Industry_Portfolios"),
          "Europe": ("Europe_3_Factors","Europe_6_Portfolios_ME_BE-ME"),
          "Japan": ("Japan_3_Factors","Japan_6_Portfolios_ME_BE-ME")}
BLOCKS = [(1996,2000),(2001,2005),(2006,2010),(2011,2015),(2016,2020),(2021,2024)]


def read(directory, stem):
    name = stem+"_CSV.zip"
    archive = directory/name
    digest = json.loads((ROOT/"manifest.json").read_text())[name]["sha256"]
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        print("note:",name,"has been revised since the book; results will differ slightly")
    with zipfile.ZipFile(archive) as packed:
        lines = packed.read(packed.namelist()[0]).decode("latin1").splitlines()
    rows = list(csv.reader(lines))
    start = next(i for i,row in enumerate(rows) if row and row[0].strip().isdigit() and len(row[0].strip())==6)
    labels = [v.strip() for v in rows[start-1][1:]]
    data = {}
    for row in rows[start:]:
        if not row or not row[0].strip().isdigit() or len(row[0].strip())!=6:
            break
        month = row[0].strip()
        if month in data:
            raise ValueError("duplicate month")
        data[month] = [float(v) for v in row[1:]]
    values = np.array([data[m] for m in MONTHS])
    if not np.isfinite(values).all() or np.isin(values,[-99.99,-999]).any():
        raise ValueError("missing observation")
    return labels, values


def se(x):
    d = x-x.mean()
    n = len(d)
    lrv = d@d/n
    for lag in range(1,6):
        lrv += 2*(1-lag/6)*(d[lag:]@d[:-lag])/n
    return np.sqrt(max(lrv,0)/n)


def table(headers, rows):
    lines = [r"\begin{center}\small\begin{tabular}{l"+"r"*(len(headers)-1)+r"}\toprule",
             " & ".join(headers)+r"\\\midrule"]
    for row in rows:
        lines.append(" & ".join(f"{v:.3f}" if isinstance(v,(float,np.floating)) else str(v) for v in row)+r"\\")
    return "\n".join(lines+[r"\bottomrule\end{tabular}\end{center}"])


def main(directory):
    report, ledger, panels = [], [], {}
    names = ["US","Europe","Japan"]
    for (region,(fac,port)),key in zip(PANELS.items(),names):
        flabel,f = read(directory,fac)
        labels,total = read(directory,port)
        x = f[:,flabel.index("Mkt-RF")]
        y = total-f[:,[flabel.index("RF")]]
        a,b = market_fit(x,y)
        e = y-a-x[:,None]*b
        assert np.allclose(e.mean(axis=0),0) and np.allclose(x@e,0)
        rolling = rolling_betas(x,y,60)
        fits, errs = [], []
        for t,betas in enumerate(rolling,60):
            intercept,slope = market_fit(betas,y[t])
            fits.append([intercept,slope,x[t],slope-x[t],np.std(betas)])
            forecasts = [np.zeros(len(b)), y[t-60:t].mean(axis=0),betas*x[t-60:t].mean()]
            errs.append([np.mean((y[t]-forecast)**2) for forecast in forecasts])
            ledger.append([region,MONTHS[t],*fits[-1],*errs[-1]])
        fits,errs = np.array(fits),np.array(errs)
        panels[key] = (fits,errs)
        assetrows = [(label,y[:,i].mean(),b[i],a[i],1-e[:,i].var()/y[:,i].var(),
                      rolling[:,i].min(),rolling[:,i].max()) for i,label in enumerate(labels)]
        summary = [(s,v.mean(),se(v),v.mean()-1.96*se(v),v.mean()+1.96*se(v))
                   for s,v in zip(["Intercept","Beta price","Market premium","Price minus market"],fits.T[:4])]
        for suffix,headers,rows in [
            ("assets",["Portfolio","Mean","Beta","Alpha","$R^2$","Min beta","Max beta"],assetrows),
            ("tests",["Monthly quantity","Mean","SE","Lower","Upper"],summary)]:
            report.append(r"\newcommand{\capm"+key+suffix+"}{%\n"+table(headers,rows)+"}\n")
        fig, ax = plt.subplots(2,1,figsize=(5.0,4.0),layout="constrained")
        ax[0].scatter(b,y.mean(axis=0),s=18)
        grid=np.linspace(b.min()-.03,b.max()+.03,50)
        ax[0].plot(grid,grid*x.mean(),color=".35",lw=1)
        ax[0].set(xlabel="Full-sample beta",ylabel="Mean excess (%)")
        years=1996+np.arange(len(rolling))/12
        for i in [int(np.argmin(b)),int(np.argmax(b))]:
            ax[1].plot(years,rolling[:,i],lw=1,label=labels[i])
        ax[1].set(xlabel="Target year",ylabel="Trailing beta")
        ax[1].legend(frameon=False,fontsize=8,ncol=2)
        for sub in ax:
            sub.spines[["top","right"]].set_visible(False)
        fig.savefig(ROOT/(key+".pdf"),metadata={"CreationDate":None,"ModDate":None})
        plt.close(fig)
    for i,(lo,hi) in enumerate(BLOCKS):
        mask=np.array([lo<=int(m[:4])<=hi for m in MONTHS[60:]])
        rows, scores = [], []
        for key,(fits,errs) in panels.items():
            a,b,m,g,spread=fits[mask].mean(axis=0)
            rows.append((key,a,b,m,g,spread))
            scores.append((key,*np.sqrt(errs[mask].mean(axis=0)),(errs[mask,2]-errs[mask,1]).mean()))
        for suffix,headers,body in [
            ("prices",["Market","Intercept","Price","Premium","Gap","Beta SD"],rows),
            ("forecast",["Market","Zero","Mean","Beta","MSE gap"],scores)]:
            report.append(r"\newcommand{\capmblock"+chr(65+i)+suffix+"}{%\n"+table(headers,body)+"}\n")
    (ROOT/"tables.tex").write_text("\n".join(report))
    with (ROOT/"monthly.csv").open("w",newline="") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(["region","target","intercept","price","market","gap","beta_sd","zero_mse","mean_mse","beta_mse"])
        writer.writerows(ledger)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
