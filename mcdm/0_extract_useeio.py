"""Stage 0 (optional). Rebuild data/cases/useeio_v2.0.1.csv from the published USEEIO workbook.

Usage: python 0_extract_useeio.py USEEIOv2.0.1-411.xlsx [OUTPUT.csv]
The output is already in data/cases, so the other stages do not need this one. Source and hash: data/SOURCES.md.
"""

import csv
import sys

from openpyxl import load_workbook

from ranking.criteria import CRITERIA
from ranking.paths import CASE_DATA

CODES = ("GHG", "ACID", "HRSP", "OZON", "SMOG", "ETOX", "HCAN", "HNCN")  # in the order of CRITERIA


def extract(source, destination):
    workbook = load_workbook(source, read_only=True, data_only=True)
    contents = {row[0]: row[1] for row in workbook["Contents"].values if row[0]}
    if contents.get("N") != "Direct + indirect impact coefficients":
        raise ValueError("Sheet N is not the total impact matrix")
    indicator = {row[3]: row[2] for row in list(workbook["indicators"].values)[1:]}  # code -> name
    label = {row[1]: row[2] for row in list(workbook["commodities_meta"].values)[1:]}
    header, *rows = workbook["N"].values
    ids, impacts = header[1:], {row[0]: row[1:] for row in rows}
    if len(ids) != 411 or len(set(ids)) != 411 or set(ids) != set(label):
        raise ValueError("Expected the 411 uniquely identified U.S. commodities")
    with open(destination, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("id", "name", *CRITERIA))
        writer.writerows((i, label[i], *(float(impacts[indicator[c]][k]) for c in CODES)) for k, i in enumerate(ids))


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    extract(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else CASE_DATA / "useeio_v2.0.1.csv")
