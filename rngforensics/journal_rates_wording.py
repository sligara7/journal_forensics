"""Do a journal's spreadsheets hold the data behind its figures? A check on the PEERS list in journal_rates.py.

For 40 random 2025 (June to December) open-access papers with a spreadsheet, per journal: how many mention "source data"
or "supporting data values" anywhere in the article text.

usage: python3 -I journal_rates_wording.py
"""
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from journal_rates_fetch import OA, S3, get, search

for journal in ["Nat Commun", "Nature", "Commun Biol", "J Clin Invest", "JCI Insight", "PLoS One", "Sci Rep", "PeerJ"]:
    ids = search(f'"{journal}"[jour] AND 2025/06:2025/12[pdat] AND {OA}', 9999)[1]
    random.Random(1).shuffle(ids)
    n = k = 0
    for i in ids:
        if n == 40:
            break
        listing = get(S3 + f"?list-type=2&prefix=PMC{i}.").decode()
        xml = re.search(r"<Key>([^<]+\.xml)</Key>", listing)
        if not xml or not re.search(r"\.(xlsx|xlsm|xls|csv|tsv)</Key>", listing, re.I):
            continue
        n += 1
        k += bool(re.search(r"source data|supporting data values", get(S3 + xml.group(1)).decode("utf8", "replace"), re.I))
    print(f"{journal}: {k} of {n}", flush=True)
