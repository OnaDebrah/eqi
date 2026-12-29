import csv,random,math,datetime
from pathlib import Path
p=Path(__file__).resolve().parents[2]/"datasets"
def csvout(n,heads,rows):
 path=p/n; path.parent.mkdir(parents=True,exist_ok=True)
 with path.open("w",newline="") as f:
  w=csv.writer(f);w.writerow(heads);w.writerows(rows)
rng=random.Random(42); data=[]; prices=[100.,100.]
for i in range(60):
 d=datetime.date(2000,1,1)+datetime.timedelta(days=i); z=rng.gauss(0,1)
 for j in range(2):
  prices[j]*=math.exp(.0002+.01*(.5*z+math.sqrt(.75)*rng.gauss(0,1)))
  data.append((f'SYN{j+1}',f'{d}T16:00:00Z',f'{d}T16:00:00Z',f'{d}T16:01:00Z',f'{d}T16:02:00Z',format(prices[j],'.10f'),'USD'))
csvout('fixtures/synthetic_prices.csv',['instrument_id','event_time','published_time','available_time','ingested_time','close','currency'],data)
