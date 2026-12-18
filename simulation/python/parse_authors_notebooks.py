"""Extract the per-lag R2 printouts of the authors' notebooks into a CSV.

The notebooks Volve-Dataset/Integrated{SISO,SISO-Static,MISO,MISO-Static}.EXPORT.W1.ipynb
of github.com/prj-phcp/sklearn-sid print, for every regressor and lag ("Trying order"),
OSA and FS R2 on the training block and on the whole record (their "Test" set is
X1_te = X1[:, :], the paper's "total dataset"). Only the saved text output is read;
nothing in the notebooks is executed.

usage (from simulation/python):
  .venv/Scripts/python -I parse_authors_notebooks.py <out.csv> siso=<IntegratedSISO...ipynb> \
      siso_uk=<...SISO-Static...> miso=<...MISO...> miso_uk=<...MISO-Static...>
"""
import csv
import json
import re
import sys

KEYS = {"OSA (Train)": "osa_train", "OSA (Test)": "osa_total",
        "FS (Train)": "fs_train", "FS (Test)": "fs_total"}
COLS = ["config", "model", "lag", "osa_train", "osa_total", "fs_train", "fs_total", "cell"]


def parse(cfg: str, path: str) -> list[dict]:
    rows = []
    nb = json.load(open(path, encoding="utf-8"))
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code" or "Trying order" not in "".join(c["source"]):
            continue
        text = "".join("".join(o["text"]) for o in c.get("outputs", []) if o["output_type"] == "stream")
        model = cur = None
        for line in text.splitlines():
            if m := re.match(r"Starting evaluation of model: (\S+)", line):
                model, cur = m.group(1), None
            elif m := re.match(r"\s{4}Trying order: (\d+)", line):
                cur = dict(config=cfg, model=model, lag=int(m.group(1)), cell=i)
                rows.append(cur)
            elif (m := re.match(r"\s{8}R2 score ((?:OSA|FS) \((?:Train|Test)\)):\s*(\S+)", line)) and cur:
                cur[KEYS[m.group(1)]] = float(m.group(2))
            elif line.startswith("    Tempo"):  # end of a regressor's lag loop
                cur = None
    return rows


def main():
    rows = [r for spec in sys.argv[2:] for r in parse(*spec.split("=", 1))]
    with open(sys.argv[1], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "rows written to", sys.argv[1])


if __name__ == "__main__":
    main()
