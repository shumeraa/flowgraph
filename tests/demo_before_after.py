"""Before/after demo on the synthetic scene of test_sg_pipeline.py (CPU, mock models): the pipeline with M1/M2/M3 off (behaves like
sn_graph.py) and with them on, written as one HTML page. Usage: python tests/demo_before_after.py [out.html]
The mock VLM's answers are scripted, so this shows what the pipeline does with the answers, not how good a real VLM is."""
import base64, html, io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_sg_pipeline as T
import sg_pipeline as SG

REAL = {"table": "table", "lamp": "lamp (on the table)", "X": "chair A (leaves in frames 3-7)", "Y": "chair B (arrives at frame 5)"}
COL = {"table": "#2f9e44", "lamp": "#e8a33d", "X": "#1c7ed6", "Y": "#d6336c"}
HOW = {"new": ("new ID", "#868e96"), "waft": ("flow", None), "m1_added": ("M1", "#f08c00"), "m1_linked_det": ("M1", "#f08c00"),
       "m2_linked": ("M2", "#7048e8"), "human_same": ("human", "#7048e8")}


def real_of(B, t):
    i, b = B.tracks[t]["seen"][0]; m = B.mask(i, b)
    for k, o in T.OBJ.items():
        x0, y0, x1, y1 = o["box"]
        if m[(y0 + y1) // 2, (x0 + x1) // 2]: return k


def png(img, w=440):
    img = img.resize((w, int(w * img.height / img.width))); b = io.BytesIO(); img.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def section(title, B, keep, edges):
    real = {t: real_of(B, t) for t in B.tracks}
    how = {(i, t): h for i, t, h in B.events}
    lab = {t: f"{B.ttype(t)}_{t}" for t in B.tracks}
    h = [f"<h2>{title}</h2>"]
    # frames with ID tags
    h.append('<div class="strip">' + "".join(
        f'<figure><img src="{png(SG.tag_image(B.imgs[i], [(t, B.mask(i, b)) for b, t in enumerate(B.assign[i])]))}"><figcaption>frame {i}</figcaption></figure>'
        for i in range(B.n)) + "</div>")
    # ID timeline
    h.append("<h3>Which ID each object got, frame by frame</h3><table class='tl'><tr><th>ID</th><th>real object</th>"
             + "".join(f"<th>{i}</th>" for i in range(B.n)) + "</tr>")
    for t in sorted(B.tracks):
        row = f"<tr><td><b>{lab[t]}</b>{'' if t in keep else ' <i>(dropped)</i>'}</td><td style='color:{COL[real[t]]}'>{html.escape(REAL[real[t]])}</td>"
        for i in range(B.n):
            if (i, t) in how:
                txt, c = HOW.get(how[(i, t)], (how[(i, t)], None))
                tag = "" if c is None else '<span style="background:%s">%s</span>' % (c, txt)
                row += f"<td class='on' style='background:{COL[real[t]]}'>{tag}</td>"
            else: row += "<td></td>"
        h.append(row + "</tr>")
    h.append("</table>")
    # graph
    h.append("<h3>Relations in the final graph</h3><table class='tl'><tr><th>relation</th>" + "".join(f"<th>{i}</th>" for i in range(B.n)) + "</tr>")
    for e in edges:
        row = f"<tr><td>{lab[e['source']]} <b>{e['relation']}</b> {lab[e['target']]}</td>"
        for i in range(B.n):
            row += "<td class='obs'></td>" if i in e["observed"] else ("<td class='fill'>M3</td>" if i in e["timesteps"] else "<td></td>")
        h.append(row + "</tr>")
    h.append("</table>")
    return "\n".join(h), real


def count_calls(vlm):
    out = {}
    for k, _ in vlm.calls: out[k] = out.get(k, 0) + 1
    return out


def main(out):
    runs = {}
    for name, kw in [("before", dict(m1=False, m2=False, m3=False, dyn=True)), ("after", dict(dyn=True))]:
        B, keep, edges, vlm = T.build(**kw); runs[name] = (B, keep, edges, vlm)
    rows = []
    for name, (B, keep, edges, vlm) in runs.items():
        real = {t: real_of(B, t) for t in keep}
        X = [t for t in keep if real[t] == "X"]; L = [t for t in keep if real[t] == "lamp"]; Tb = [t for t in keep if real[t] == "table"]
        xe = [e for e in edges if {e["source"], e["target"]} & set(X) and {e["source"], e["target"]} & set(Tb)]
        rows.append((name, len(keep), len(X), len(B.tracks[L[0]]["seen"]),
                     " + ".join(f"{len(e['timesteps'])}" for e in xe) or "0", sum(count_calls(vlm).values()),
                     ", ".join(f"{k} {v}" for k, v in count_calls(vlm).items())))
    secs = [section("Before: M1, M2, M3 off (like Aaron's sn_graph.py)", *runs["before"][:3])[0],
            section("After: full pipeline (M1 + M2 + M3)", *runs["after"][:3])[0]]
    g, _ = SG.write_outputs(*runs["after"][:3], [f"{i * 15:06d}" for i in range(T.N)], Path(out).parent / "demo_after_output", "mock")
    css = """body{font:14px system-ui,sans-serif;max-width:1180px;margin:24px auto;padding:0 16px;color:#212529}
    h2{margin-top:40px;border-bottom:2px solid #dee2e6;padding-bottom:4px} .strip{display:flex;flex-wrap:wrap;gap:6px}
    figure{margin:0} figure img{width:220px;display:block} figcaption{font-size:11px;text-align:center;color:#666}
    table{border-collapse:collapse;margin:8px 0} td,th{border:1px solid #dee2e6;padding:4px 7px;text-align:center}
    td:first-child,td:nth-child(2){text-align:left} .tl td.on{min-width:34px} .tl td span{color:#fff;font-size:11px;padding:1px 4px;border-radius:3px}
    .obs{background:#2f9e44} .fill{background:repeating-linear-gradient(45deg,#b2f2bb,#b2f2bb 4px,#fff 4px,#fff 8px);font-size:11px;color:#2b8a3e}
    .sum td:not(:first-child){text-align:center} pre{background:#f8f9fa;padding:12px;overflow-x:auto;font-size:12px} .note{color:#555}"""
    head = """<h1>Scene graph pipeline: before vs after the three modifications</h1>
    <p class="note">A made-up 10-frame video with mock models (no GPU), the same scene as the tests. The answers of the fake VLM are scripted,
    so this shows <i>what the pipeline does with the answers</i>, not how good a real VLM is. What happens in the video:</p>
    <ul><li>A <b>table</b> and a <b>lamp</b> are visible the whole time, but the detector misses the lamp in frame 4 (case for <b>M1</b>).</li>
    <li><b>Chair A</b> is seen in frames 0-2, goes out of view in frames 3-7 (too long for flow to bridge), and comes back in frames 8-9
    (case for <b>M2</b>, and for <b>M3</b>: "chair A next to table" should hold through the gap).</li>
    <li><b>Chair B</b> appears at frame 5. It is a different chair, so M2 must <i>not</i> merge it with chair A. It is <i>next to</i> the table in frames 5-7 and <i>behind</i> it in 8-9: one object pair, two edges with their own frames.</li></ul>
    <p>Ideal result: 4 IDs, one per real object, and the relations active in every frame.</p>"""
    summ = ("<h2>Summary</h2><table class='sum'><tr><th></th><th>IDs kept (ideal 4)</th><th>IDs for chair A (ideal 1)</th>"
            "<th>frames with the lamp (of 10)</th><th>frames where 'chair A next to table' is active (of 10)</th><th>VLM calls</th></tr>"
            + "".join(f"<tr><td><b>{n}</b></td><td>{k}</td><td>{x}</td><td>{l}</td><td>{e}</td><td>{c}<br><small>{d}</small></td></tr>" for n, k, x, l, e, c, d in rows)
            + "</table>")
    legend = ("<p class='note'>Timeline cells: coloured = the object has this ID in that frame. Label = how it got linked there: "
              "<b>new ID</b>, <b>M1</b> (recovered after the detector missed it), <b>M2</b> (VLM said: same object as before); no label = "
              "WAFT flow linked it. Relation rows: solid = the VLM stated it in that frame, striped <b>M3</b> = filled in because one object was out of view.</p>")
    js = "<h2>The JSON output of the 'after' run (scene_graph.json)</h2><pre>" + html.escape(json.dumps(g, indent=1)) + "</pre>"
    page = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Before vs after</title><style>{css}</style></head><body>{head}{summ}{legend}{''.join(secs)}{js}</body></html>"
    Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(page); print(out)
    for r in rows: print(r)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / "out/demo/before_after.html"))
