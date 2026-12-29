"""Extract the registered columns from an ECB EXR CSV download."""
import csv
import sys
from pathlib import Path


def extract(source, destination):
    observations = {}
    with open(source, newline="") as stream:
        for row in csv.DictReader(stream):
            currency, day = row["CURRENCY"], row["TIME_PERIOD"]
            if currency not in ("GBP", "USD") or not "2022-01-01" <= day <= "2023-12-31":
                continue
            if row["KEY"] != f"EXR.D.{currency}.EUR.SP00.A":
                raise ValueError("unexpected series definition")
            cell = observations.setdefault(day, {})
            if currency in cell or float(row["OBS_VALUE"]) <= 0:
                raise ValueError("invalid or duplicate fixing")
            cell[currency] = row["OBS_VALUE"]
    with destination.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["date", "USD", "GBP"])
        for day, quotes in sorted(observations.items()):
            if quotes.keys() == {"GBP", "USD"}:
                writer.writerow([day, quotes["USD"], quotes["GBP"]])


if __name__ == "__main__":
    extract(sys.argv[1], Path(__file__).with_name("ecb_fx.csv"))
