"""Find price inconsistencies across Polymarket and Kalshi.

The scanner reads public market data, models the taker fee on each venue, and
reports two kinds of signal:

* a **basket**: buy YES on every outcome of one mutually exclusive event for
  less than $1.00, so one of them must pay $1.00;
* a **cross**: buy YES on one venue and NO on the other for less than $1.00.

It also lists price gaps between matched markets. A gap is not free money; it
shows where the two venues disagree.
"""
