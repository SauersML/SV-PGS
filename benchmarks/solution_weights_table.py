"""python benchmarks/solution_weights_table.py COMMIT OUT OUTPUT...: the ROW lines that the three scripts print, as this experiment's ``fits.tsv``."""
import csv, json, re, sys
from pathlib import Path

FITS = ("scenario", "heritability", "seed", "trained", "people", "records", "variants", "method", "scored", "r2", "slope", "converged", "seconds", "peak_gb", "cores", "commit", "tool", "python", "processor", "note", "people_variance", "sv")
NAMES = {
    "shapes": {"fitted": "fitted", "typed_equal": "five_shapes", "six_panel600": "six_shapes_late"},
    "candidate": {"fitted": "fitted", "by_term": "six_shapes", "fitted_term": "fitted_term"},
    "weights": {name: name for name in ("fitted", "level", "fitted_term", "places", "places_term")},
}
"""Script -> its name for a form -> the method's name in the table."""

def fits(commit, outputs):
    for output in outputs:
        for line in Path(output).read_text(errors="replace").splitlines():
            if line.startswith("RIDGE "):
                row = json.loads(line[6:]); same = {"scenario": row["setting"], "heritability": re.search(r"_h([0-9.]+)", row["setting"])[1], "seed": row["seed"], "trained": "all", "people": 1000, "records": 600, "variants": "all", "scored": "all", "cores": 1, "commit": commit, "tool": "ridge"}
                for form, name in (("ridge", "ridge_standardized"), ("ridge per allele", "ridge_per_allele")): yield {**same, "method": name, "r2": row[form]}
                continue
            if not line.startswith("ROW "): continue
            row = json.loads(line[4:]); forms = row.get("forms", {}); script = "shapes" if "typed_equal" in forms else "candidate" if "by_term" in forms else "weights"
            setting = row["setting"]; few = "cases" in setting; seconds = row.get("cost", {}).get("fit", (None, None))[1]
            same = {"scenario": "runaway" if forms and script == "weights" and row["seed"] < 200 else setting, "heritability": re.search(r"_h([0-9.]+)", setting)[1], "seed": row["seed"], "trained": "all", "people": 2000 if few else 1000, "records": 600, "variants": "all", "scored": "all", "cores": 1, "commit": commit, "tool": "SV-PGS"}
            if not forms: yield {**same, "method": "fitted", "converged": "no" if "no solutions" in row.get("note", "") else "", "note": " ".join(re.split(r'\n|(?<="\))', row.get("note", ""))[0].split())[:120]}
            for form, name in NAMES[script].items():
                if form in forms:
                    r2, slope, people, sv = forms[form][:4]
                    yield {**same, "method": name, "r2": r2, "slope": slope, "converged": "yes" if row["certified"] else "no", "seconds": seconds if name == "fitted" else "", "people_variance": people, "sv": sv}

if __name__ == "__main__":
    rows = sorted(fits(sys.argv[1], sys.argv[3:]), key=lambda row: (row["scenario"], row["seed"], row["method"]))
    with open(sys.argv[2], "w", newline="") as file:
        table = csv.DictWriter(file, FITS, delimiter="\t", restval="", lineterminator="\n"); table.writeheader(); table.writerows(rows)
    print(len(rows), "rows")
