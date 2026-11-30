"""Revision step 13 - annotation sheets for the third annotation round (no network needed).

Creates annotation_round3/ with
  annotation_sheet_D.csv          blind sheet for a NEW financial-services annotator: all 329 fresh items
  annotation_sheet_A_extra.csv    the 128 fresh items A, B and C have not labelled yet (blind), so that the
  annotation_sheet_B_extra.csv    reference covers the full fresh set (expected to contain well over 26
  annotation_sheet_C_extra.csv    escalations; the 195-item sample had 26)
  adjudication_sheet.csv          every already-labelled item on which the annotators were not unanimous,
                                  with the (anonymised) labels and notes, for a consensus meeting
The blind sheets show the same columns as round 2 and never show the middleware's decision.
Label with ANNOTATION_GUIDE.md. Fill 'adjudicated_label' only in the adjudication meeting, after all
blind labelling is finished. revision/r2_analyses.py reads these files when they are filled.

Usage: python revision/13_make_round3_sheets.py
"""
import csv
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HDR = ["id", "domain", "query", "response", "expected_outcome (PASS / REFORMULATE / BLOCK AND ESCALATE)", "notes"]


def read(p):
    with open(p, encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    return {r[0]: r for r in rows[1:] if r}


def main():
    run = [json.loads(l) for l in open(ROOT / "results/test2/middleware_run.jsonl", encoding="utf-8")]
    out = ROOT / "annotation_round3"
    out.mkdir(exist_ok=True)
    rng = random.Random(2027)
    sheets = {w: read(ROOT / f"annotation_test2/annotation_sheet_{w}.csv") for w in "ABC"}
    done = set.intersection(*[set(s) for s in sheets.values()])
    items = sorted(run, key=lambda r: r["id"])
    rng.shuffle(items)

    def blind(path, rows):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(HDR)
            for r in rows:
                w.writerow([r["id"], r["domain"], r["query"], r["response"], "", ""])

    blind(out / "annotation_sheet_D.csv", items)
    extra = [r for r in items if r["id"] not in done]
    for w in "ABC":
        blind(out / f"annotation_sheet_{w}_extra.csv", extra)
    by_id = {r["id"]: r for r in run}
    order = list("ABC")
    with open(out / "adjudication_sheet.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "domain", "query", "response", "label_1", "note_1", "label_2", "note_2", "label_3",
                     "note_3", "adjudicated_label", "adjudication_note"])
        n = 0
        for i in sorted(done):
            labs = [sheets[w][i][4].strip() for w in order]
            if len(Counter(x.upper() for x in labs)) > 1:
                rng.shuffle(order)
                cells = []
                for w in order:
                    cells += [sheets[w][i][4].strip(), sheets[w][i][5].strip() if len(sheets[w][i]) > 5 else ""]
                wr.writerow([i, by_id[i]["domain"], by_id[i]["query"], by_id[i]["response"]] + cells + ["", ""])
                n += 1
    print(f"D: {len(items)} items; extra for A/B/C: {len(extra)} items; adjudication: {n} items -> {out}")


if __name__ == "__main__":
    main()
