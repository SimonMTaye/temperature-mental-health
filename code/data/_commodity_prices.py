"""Commodity-price helpers used by data builds and analysis scripts.

PALM_PRICE_FULL comes from the source set by config.COMMODITY_PRICE_SOURCE:
the hard-coded PALM_PRICE_MANUAL below ("manual", default), or the World Bank
Pink Sheet spreadsheet ("pink_sheet"). Both give identical values for the
January 2025 release.
"""

from data._commodity_prices_from_pinksheet import read_palm_price
from data.config import COMMODITY_PRICE_SOURCE

# World Bank Pink Sheet, "Palm oil" column (Malaysia FOB, USD/MT), Jan 2025 release.
PALM_PRICE_MANUAL = {
    (2007, 1): 637.59,
    (2007, 2): 645.20,
    (2007, 3): 660.93,
    (2007, 4): 743.45,
    (2007, 5): 816.09,
    (2007, 6): 833.19,
    (2007, 7): 854.52,
    (2007, 8): 830.65,
    (2007, 9): 851.63,
    (2007, 10): 926.20,
    (2007, 11): 998.57,
    (2007, 12): 1002.22,
    (2008, 1): 1122.15,
    (2008, 2): 1268.63,
    (2008, 3): 1377.22,
    (2008, 4): 1320.11,
    (2008, 5): 1326.45,
    (2008, 6): 1293.21,
    (2008, 7): 1213.48,
    (2008, 8): 963.57,
    (2008, 9): 826.02,
    (2008, 10): 635.75,
    (2008, 11): 581.25,
    (2008, 12): 587.24,
    (2009, 1): 658.55,
    (2009, 2): 655.66,
    (2009, 3): 660.48,
    (2009, 4): 799.70,
    (2009, 5): 872.61,
    (2009, 6): 788.57,
    (2009, 7): 698.48,
    (2009, 8): 746.05,
    (2009, 9): 703.85,
    (2009, 10): 724.66,
    (2009, 11): 763.33,
    (2009, 12): 821.81,
    (2010, 1): 830.88,
    (2010, 2): 830.00,
    (2010, 3): 862.83,
    (2010, 4): 862.71,
    (2010, 5): 855.31,
    (2010, 6): 825.68,
    (2010, 7): 844.43,
    (2010, 8): 943.73,
    (2010, 9): 948.88,
    (2010, 10): 1025.83,
    (2010, 11): 1131.36,
    (2010, 12): 1234.64,
    (2011, 1): 1303.57,
    (2011, 2): 1327.21,
    (2011, 3): 1241.74,
    (2011, 4): 1219.61,
    (2011, 5): 1230.12,
    (2011, 6): 1192.38,
    (2011, 7): 1183.45,
    (2011, 8): 1205.48,
    (2011, 9): 1137.25,
    (2011, 10): 1044.75,
    (2011, 11): 1113.38,
    (2011, 12): 1121.50,
    (2012, 1): 1123.50,
    (2012, 2): 1146.25,
    (2012, 3): 1195.34,
    (2012, 4): 1233.61,
    (2012, 5): 1125.00,
    (2012, 6): 1027.74,
    (2012, 7): 1052.84,
    (2012, 8): 1022.38,
    (2012, 9): 1001.38,
    (2012, 10): 886.00,
    (2012, 11): 863.18,
    (2012, 12): 843.55,
    (2013, 1): 884.52,
    (2013, 2): 919.58,
    (2013, 3): 891.50,
    (2013, 4): 874.17,
    (2013, 5): 879.47,
    (2013, 6): 876.88,
    (2013, 7): 827.09,
    (2013, 8): 819.29,
    (2013, 9): 826.25,
    (2013, 10): 859.66,
    (2013, 11): 904.05,
    (2013, 12): 886.25,
    (2014, 1): 862.63,
    (2014, 2): 904.34,
    (2014, 3): 953.81,
    (2014, 4): 926.63,
    (2014, 5): 898.42,
    (2014, 6): 861.88,
    (2014, 7): 853.69,
    (2014, 8): 778.69,
    (2014, 9): 760.75,
    (2014, 10): 764.40,
    (2014, 11): 764.75,
    (2014, 12): 719.64,
    (2015, 1): 719.64,
    (2015, 2): 723.04,
    (2015, 3): 698.86,
    (2015, 4): 682.75,
    (2015, 5): 697.35,
    (2015, 6): 705.91,
    (2015, 7): 680.00,
    (2015, 8): 601.38,
    (2015, 9): 599.50,
    (2015, 10): 636.67,
    (2015, 11): 608.21,
    (2015, 12): 607.38,
}

if COMMODITY_PRICE_SOURCE == "manual":
    PALM_PRICE_FULL = PALM_PRICE_MANUAL
elif COMMODITY_PRICE_SOURCE == "pink_sheet":
    PALM_PRICE_FULL = read_palm_price()
else:
    raise ValueError(f"Unknown COMMODITY_PRICE_SOURCE: {COMMODITY_PRICE_SOURCE!r}")

PALM_PROVS = {
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    21,
    61,
    62,
    63,
    64,
}

COAL_PROVS = {16, 63, 64}

# Top rubber provinces: North Sumatra, Riau, Jambi, South Sumatra, West Kalimantan.
RUBBER_PROVS = {12, 14, 15, 16, 61}

# Top coffee provinces: Aceh, North Sumatra, South Sumatra, Lampung, Bali, Sulawesi.
COFFEE_PROVS = {11, 12, 16, 18, 51, 73}


def price_decline_lookup(
    prices: dict[tuple[int, int], float], months: int
) -> dict[tuple[int, int], float]:
    """Build a month lookup for positive percentage declines over a trailing window."""
    rows = sorted(prices.items())
    keys = [k for k, _ in rows]
    vals = [v for _, v in rows]
    decline = {}
    for i, (yr, mo) in enumerate(keys):
        if i < months:
            continue
        prev_yr, prev_mo = keys[i - months]
        gap_months = (yr - prev_yr) * 12 + (mo - prev_mo)
        if gap_months != months:
            continue
        chg = (vals[i] - vals[i - months]) / vals[i - months]
        decline[(yr, mo)] = max(-chg, 0.0)
    return decline


PALM_3MO_DECLINE = price_decline_lookup(PALM_PRICE_FULL, 3)
