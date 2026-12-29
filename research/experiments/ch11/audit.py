"""Descriptive replay of the saved 2023 point forecasts, without refitting."""
import csv
import json
from datetime import date
from math import sqrt
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
MODELS = ("average", "arima", "var", "state")
LABELS = ("Window mean", "ARIMA", "VAR", "Local level")


def gap(row, model):
    return row[model + "_error"]**2 - row["actual"]**2


def table(head, rows):
    layout = "l" + "r" * (len(head) - 1)
    lines = [r"\begin{center}\small\begin{tabular}{"+layout+r"}\toprule",
             " & ".join(head)+r"\\\midrule"]
    for row in rows:
        lines.append(" & ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in row)+r"\\")
    lines.append(r"\bottomrule\end{tabular}\end{center}")
    return "\n".join(lines)


def main():
    with (ROOT / "forecasts.csv").open() as stream:
        rows = [{k: v if k in ("origin", "target") else float(v)
                 for k, v in row.items()} for row in csv.DictReader(stream)]
    saved = json.loads((ROOT / "results.json").read_text())["fx"]
    assert len(rows) == saved["n"]
    for row in rows:
        assert row["origin"] < row["target"]
        for m in ("zero", *MODELS):
            assert abs(row["actual"]-row[m]-row[m+"_error"]) < 1e-10
    sections = {}
    terms = []
    for name,m in zip(LABELS, MODELS):
        charge = mean(r[m]**2 for r in rows)
        credit = mean(2*r[m]*r["actual"] for r in rows)
        assert abs(charge-credit-saved["scores"][m]["delta"]) < 1e-8
        terms.append((name,charge,credit,charge-credit))
    sections["alignment"] = table(("Policy","Amplitude","Alignment","Excess loss"),terms)
    months = []
    for month in range(1,13):
        subset = [r for r in rows if int(r["target"][5:7])==month]
        months.append((month,len(subset),sqrt(mean(r["actual"]**2 for r in subset)),
                       *(mean(gap(r,m) for r in subset) for m in ("arima","state"))))
    assert abs(sum(n*a for _,n,_,a,_ in months)/len(rows)-saved["scores"]["arima"]["delta"])<1e-8
    sections["months"] = table(("Month","Origins","Zero RMSE","ARIMA gap","Filter gap"),months)
    influence = []
    ranked = sorted(rows,key=lambda r:abs(gap(r,"arima")),reverse=True)
    total = sum(gap(r,"arima") for r in rows)
    for r in ranked[:7]:
        g=gap(r,"arima")
        influence.append((r["target"],r["actual"],r["arima"],g,(total-g)/(len(rows)-1)))
    sections["influence"]=table(("Target date","Actual","Forecast","Gap","Other dates' mean"),influence)
    clock = []
    for label,lo,hi in [("One day",1,1),("Two days",2,2),("Three days",3,3),("Four or more",4,366)]:
        subset = [r for r in rows if lo <= (date.fromisoformat(r["target"])-date.fromisoformat(r["origin"])).days <= hi]
        if subset:
            clock.append((label,len(subset),mean(abs(r["actual"]) for r in subset),
                          *(mean(gap(r,m) for r in subset) for m in ("average","var"))))
    sections["clock"]=table(("Calendar gap","Origins","Mean $|y|$","Mean rule gap","VAR gap"),clock)
    loss = []
    for name,m in zip(LABELS, MODELS):
        diffs=[abs(r[m+"_error"])-abs(r["actual"]) for r in rows]
        winning=[d for d in diffs if d<0]
        losing=[d for d in diffs if d>0]
        loss.append((name,len(winning),mean(winning),len(losing),mean(losing),mean(diffs)))
    sections["absolute"]=table(("Model","Wins","Mean gain$^*$","Losses","Mean cost","Net"),loss)
    hac=[]
    for bandwidth in (0,1,3,5,10,20):
        output=[bandwidth]
        for m in ("arima","state"):
            d=[gap(r,m) for r in rows]
            avg=mean(d)
            c=[v-avg for v in d]
            v=sum(x*x for x in c)/len(c)
            for k in range(1,bandwidth+1):
                v+=2*(1-k/(bandwidth+1))*sum(a*b for a,b in zip(c[k:],c))/len(c)
            se=sqrt(max(v,0)/len(c))
            output.extend([avg-1.96*se,avg+1.96*se])
            if bandwidth==5:
                assert abs(output[-1]-saved["scores"][m]["upper"])<1e-8
        hac.append(output)
    sections["bandwidth"]=table(("Lag","ARIMA lower","ARIMA upper","Filter lower","Filter upper"),hac)
    (ROOT/"audit-tables.tex").write_text("\n".join(
        "\\newcommand{\\fxaudit"+key+"}{%\n"+value+"}\n" for key,value in sections.items()))


if __name__ == "__main__":
    main()
