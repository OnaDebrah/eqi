# C45-ENGINE-01: details fixed before the run

`manifest.json` holds the design registered on 2026-12-11. This file adds the details it left open. Both, with the fixture and the source files, are hashed in `freeze.json` before the registered run.

## Fixture
`fixture.csv` is written by hand: two invented instruments, six sessions, whole-share targets. A target is known after that session's close. The last session has no target, because no later session could fill it. The rows were chosen to include upward and downward gaps, orders above and below the volume cap, a cap that is not a whole number, an unchanged target and a full exit. No outcome was calculated before the file was fixed.

## Rules left open by the design
- An order is the target minus the shares held. A residual is cancelled at the end of the session, so the next order starts again from the shares actually held.
- The cap is 10% of the session's volume, rounded down to whole shares. The whole session's volume is not known at the open, so the cap limits size after the fact; it is not a trading rule.
- A buy pays the reference price plus USD 0.02 and a sale receives it minus USD 0.02. An order that fills any quantity pays USD 1.
- Within a session ALFA is processed before BETA. Cash may never be negative; either engine stops if it is.
- The comparator fills at the close of the signal session, before that session's valuation.

## Reconciliation
The two engines share only `fixture.csv`. After each fill, compare instrument, signed quantity, price, cash and both positions. After each session, compare cash, positions and equity. Quantities must be equal; money must agree within USD 0.000001. The recorded Python fills are also replayed through the ledger class printed in the chapter.

## Exploratory addition
Two mixed cases, next open without the cap and same close with the cap, are run to separate timing from capacity. They were not in the registered design and are reported as exploratory.

## Stopping rule
One run. A failed reconciliation is reported before anything is corrected.
