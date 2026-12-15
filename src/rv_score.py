"""Results of the human review so far: reads every answers*.csv in review/ plus review/key/. Usage: python rv_score.py"""
import csv, json, re
from collections import defaultdict
from rv_build import RV

MAIN = {"1_baseline": "missed_count", "2_m1": "still_visible", "3_m2": "same_as", "4_m3": "still_true"}
pct = lambda a, b: f"{100 * a / b:.0f}% ({a}/{b})" if b else "no answers yet"


def marked(text, allowed):
    """IDs typed in a cell ("3 7", "r2, r5") that really exist in the picture."""
    return {x if x in allowed else "r" + x for x in re.findall(r"r?\d+", (text or "").lower())} & allowed


def valid(m, v, k):
    if m == "1_baseline": return v.isdigit()
    if m == "3_m2": return v in ("none", "u") or set(re.split(r"[\s,;]+", v)) <= set("abcd"[:k["n"]])
    return v in ("y", "n", "u")


def main():
    R, bad = defaultdict(list), []
    for p in sorted(RV.glob("set_*/*/answers*.csv")):
        m = p.parent.name; key = json.load(open(RV / "key" / f"{p.parent.parent.name}_{m}.json"))
        for r in csv.DictReader(open(p, newline="")):
            r = {c: (v or "").strip() for c, v in r.items() if isinstance(c, str) and not isinstance(v, list)}; v = r.get(MAIN[m], "").lower(); v = {"yes": "y", "no": "n"}.get(v, v)
            if r["image"] not in key or (v and not valid(m, v, key[r["image"]])): bad.append(f"{p.relative_to(RV)} {r['image']}: {MAIN[m]} = {v!r}")
            elif v: R[m].append((v, r, key[r["image"]]))

    n = wl = nx = nr = wr = miss = 0
    for v, r, k in R["1_baseline"]:
        o = {str(t) for t, _ in k["objects"]}; rel = {x for x, _ in k["relations"]}; no = marked(r["not_an_object"], o)
        n += len(o); nx += len(no); wl += len(marked(r["wrong_label"], o) - no); nr += len(rel); wr += len(marked(r["wrong_relations"], rel)); miss += int(v)
    F = len(R["1_baseline"]); print(f"BASELINE: {F} frames\n  objects right       {pct(n - wl - nx, n)}   wrong name {wl}, not an object {nx}\n  relations right     {pct(nr - wr, nr)}")
    print("  missed per frame    " + (f"{miss / F:.1f}" if F else "no answers yet"))

    a = R["2_m1"]; oc = lambda x: x[1]["outline_correct"].lower()[:1]; vis, gone = [x for x in a if x[0] == "y"], [x for x in a if x[0] == "n"]
    fnd = [x for x in vis if x[2]["found"] and oc(x) in ("y", "n")]; good = sum(oc(x) == "y" for x in fnd); todo = sum(x[2]["found"] and not oc(x) for x in vis)
    print(f"M1: {len(a)} cases, {len(a) - len(vis) - len(gone)} cannot tell" + (f", {todo} still need outline_correct" if todo else ""))
    print(f"  added objects that were right          {pct(good, len(fnd) + sum(x[2]['found'] for x in gone))}\n  still-visible objects it recovered     {pct(good, len(fnd) + sum(not x[2]['found'] for x in vis))}")

    a = [x for x in R["3_m2"] if x[0] != "u"]; mer = [x for x in a if x[2]["answer"] in tuple("ABCD")]; back = [x for x in a if x[0] != "none"]; hit = lambda x: x[2]["answer"].lower() in re.split(r"[\s,;]+", x[0])
    print(f"M2: {len(R['3_m2'])} cases, {len(R['3_m2']) - len(a)} cannot tell\n  merges that were right                 {pct(sum(x[0] != 'none' and hit(x) for x in mer), len(mer))}\n  returning objects it recognised        {pct(sum(map(hit, back)), len(back))}")

    a = [x for x in R["4_m3"] if x[0] != "u"]; print(f"M3: {len(R['4_m3'])} cases, {len(R['4_m3']) - len(a)} cannot tell")
    for s in ("baseline", "baseline + M2"):
        q = [x for x in a if x[2]["source"] == s]; print(f"  filled gaps that were right, {s:14s}{pct(sum(x[0] == 'y' for x in q), len(q))}")
    if bad: print("\nCould not read these answers, please fix them:\n  " + "\n  ".join(bad))


if __name__ == "__main__":
    main()
