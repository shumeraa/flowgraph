"""Add the pipeline and results slides to a copy of the project deck (same layouts, fonts and colours; the other slides are unchanged).
Needs python-pptx. Usage: python slides/build_slides.py   (run make_images.py and make_eval_images.py first)"""
import copy
from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE, PP_PLACEHOLDER
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches as I, Pt
D = Path(__file__).resolve().parent; IMG = D / "img"
SRC, OUT = D / "3D Deep Learning Final Project.pptx", D / "3D Deep Learning Final Project - pipeline slides.pptx"
ORANGE, TEXT, GREY = "BF5700", "3F3F3F", "7F7F7F"
rgb = RGBColor.from_string
prs = Presentation(SRC); S = list(prs.slides); approach, blank = S[2], S[3]
TITLE_BOX, BODY_BOX = (.3, .52, 9.4, .6), (.3, 1.3, 9.4, 3.8)                           # inches: x, y, width, height
def place(q, x, y, w, h): q.left, q.top, q.width, q.height = I(x), I(y), I(w), I(h)
TITLE_PT = 28                                                                        # was 44; set in the layout, so all content slides follow
for q in approach.slide_layout.placeholders:
    if q.placeholder_format.type == PP_PLACEHOLDER.TITLE: place(q, *TITLE_BOX); q._element.txBody.find(qn("a:lstStyle")).find(qn("a:lvl1pPr")).find(qn("a:defRPr")).set("sz", str(TITLE_PT * 100))
for q in approach.slide_layout.placeholders:
    if q.placeholder_format.type != PP_PLACEHOLDER.TITLE: place(q, *BODY_BOX)
for s in S[1:]:
    for q in s.placeholders: place(q, *(TITLE_BOX if q.placeholder_format.type == PP_PLACEHOLDER.TITLE else BODY_BOX))
T0 = copy.deepcopy(approach.shapes.title._element)


def new(title, notes, slide=None):
    s = slide or prs.slides.add_slide(approach.slide_layout)
    for p in list(s.placeholders): p._element.getparent().remove(p._element)
    s.shapes._spTree.append(copy.deepcopy(T0)); s.shapes.title.text_frame.paragraphs[0].runs[0].text = title
    s.notes_slide.notes_text_frame.text = notes; return s


def text(s, x, y, w, h, paras, size=14, color=TEXT, bold=False, align=None, name=None, after=0):
    """paras: list of str or list of (str, bold, colour) runs. Calibri, as in the template's body text"""
    t = s.shapes.add_textbox(I(x), I(y), I(w), I(h)); f = t.text_frame; f.word_wrap = True; t.name = name or "Text"
    f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0
    for k, p in enumerate(paras if isinstance(paras, list) else [paras]):
        q = f.paragraphs[0] if k == 0 else f.add_paragraph(); q.space_after = Pt(after)
        if align: q.alignment = align
        for r in ([(p, bold, color)] if isinstance(p, str) else p):
            u = q.add_run(); u.text = r[0]; u.font.size = Pt(size); u.font.bold = r[1]; u.font.name = "Calibri"; u.font.color.rgb = rgb(r[2])
    return t


def pic(s, f, x, y, w, alt):
    p = s.shapes.add_picture(str(IMG / f), I(x), I(y), I(w)); p._element.nvPicPr.cNvPr.set("descr", alt); p.name = alt[:40]; return p


def arrow(s, x, y, w=0.2, h=0.26):
    a = s.shapes.add_shape(MSO_SHAPE.CHEVRON, I(x), I(y), I(w), I(h)); a.fill.solid(); a.fill.fore_color.rgb = rgb(ORANGE); a.line.fill.background(); a.name = "Arrow"


def style(c, kind, w=1.75):
    c.line.width = Pt(w); c.line.color.rgb = rgb({"on": ORANGE, "under": "222222", "next to": "9A9A9A"}[kind])
    if kind == "under": c.line.dash_style = MSO_LINE.DASH
    if kind != "next to":
        ln = c.line._get_or_add_ln(); e = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}); ln.append(e)


# the 8 objects and 13 relations of frame 13 as they are in the final graph of scene0482_00 (wall nodes left out)
NODE = {19: ("paper 19", .10, .08, "7850D2"), 26: ("book 26", .37, .08, "D73232"), 30: ("book 30", .64, .08, "14643C"), 20: ("paper 20", .91, .08, "1E82D2"),
        24: ("cabinet 24", .26, .43, "008C82"), 7: ("printer 7", .91, .43, "E87722"), 11: ("bin 11", .60, .69, "C8288C"), 21: ("floor 21", .60, .95, "6E961E")}
TOP, LEFT, BOT, RIGHT = 0, 1, 2, 3
EDGE = [(19, BOT, "on", 24, TOP), (26, BOT, "on", 24, TOP), (30, BOT, "on", 24, TOP), (20, BOT, "on", 7, TOP), (19, RIGHT, "next to", 26, LEFT),
        (26, RIGHT, "next to", 30, LEFT), (24, RIGHT, "next to", 7, LEFT), (11, TOP, "next to", 24, RIGHT), (11, LEFT, "under", 24, BOT), (11, RIGHT, "next to", 7, LEFT),
        (24, BOT, "on", 21, LEFT), (7, BOT, "on", 21, RIGHT), (11, BOT, "on", 21, TOP)]


def graph(s, x, y, w, h, nw=.8, nh=.3, size=11, labels=True, lw=1.75):
    sh = {}
    for k, (t, u, v, c) in NODE.items():
        b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if labels else MSO_SHAPE.OVAL, I(x + u * w - nw / 2), I(y + v * h - nh / 2), I(nw), I(nh))
        b.fill.solid(); b.fill.fore_color.rgb = rgb(c); b.line.fill.background(); b.name = t; f = b.text_frame; f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0
        f.word_wrap = False; f.vertical_anchor = MSO_ANCHOR.MIDDLE; sh[k] = b
        if labels:
            p = f.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; r = p.add_run(); r.text = t; r.font.size = Pt(size); r.font.bold = True; r.font.name = "Calibri"; r.font.color.rgb = rgb("FFFFFF")
    ov = {TOP: 0, LEFT: 2, BOT: 4, RIGHT: 6}                                         # an oval has 8 connection points
    for a, i, kind, b, j in EDGE:
        c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, 0, 0, 0, 0); q, r = sh[a], sh[b]
        pt = lambda o, d: {TOP: (o.left + o.width // 2, o.top), BOT: (o.left + o.width // 2, o.top + o.height), LEFT: (o.left, o.top + o.height // 2), RIGHT: (o.left + o.width, o.top + o.height // 2)}[d]
        c._connect_begin_to(q, i if labels else ov[i]); c._connect_end_to(r, j if labels else ov[j])
        (c.begin_x, c.begin_y), (c.end_x, c.end_y) = pt(q, i), pt(r, j)
        style(c, kind, lw); c.name = f"{NODE[a][0]} {kind} {NODE[b][0]}"


def legend(s, x, y):
    for k, (t, dx) in enumerate((("on", 0), ("under", .95), ("next to", 2.15))):
        c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, I(x + dx), I(y + .1), I(x + dx + .4), I(y + .1)); style(c, t); c.name = "Legend line"; text(s, x + dx + .47, y, .65, .22, t, 12, name="Legend")


def head(s, x, y, w, t): text(s, x, y, w, .3, t, 16, ORANGE, True, name="Heading")


# goal and motivation: the deck's own slide, finished
g = S[1]; body = next(q for q in g.placeholders if q.placeholder_format.type != PP_PLACEHOLDER.TITLE); place(body, .3, 1.25, 9.4, 2.15)
tx = body.text_frame._txBody; ps = tx.findall(qn("a:p")); main, sub = copy.deepcopy(ps[0]), copy.deepcopy(ps[1])
for q in ps: tx.remove(q)
for kind, parts in ((main, ("Goal: ", "Turn RGB video into a scene graph of objects and their physical relations")),
                    (sub, ("No training and no annotated scene data needed",)), (sub, ("Start with static scenes, then extend to dynamic ones",)),
                    (main, ("Motivation: ", "Robots and other models need labeled scenes to learn from")),
                    (sub, ("Labeling every object and relation by hand is slow",)), (sub, ("A system that builds scene graphs from plain video can help label these datasets",))):
    q = copy.deepcopy(kind); rs = q.findall(qn("a:r")); tx.append(q)
    for r, s in zip(rs, parts): r.find(qn("a:t")).text = s; r.find(qn("a:rPr")).set("sz", "1600")
    for r in rs[len(parts):]: q.remove(r)
def chip(s, x, y, t, c, w=1.0):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, I(x), I(y), I(w), I(.32)); b.fill.solid(); b.fill.fore_color.rgb = rgb(c); b.line.fill.background(); b.name = t
    f = b.text_frame; f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0; f.word_wrap = False; f.vertical_anchor = MSO_ANCHOR.MIDDLE
    q = f.paragraphs[0]; q.alignment = PP_ALIGN.CENTER; r = q.add_run(); r.text = t; r.font.size = Pt(12); r.font.bold = True; r.font.name = "Calibri"; r.font.color.rgb = rgb("FFFFFF"); return b
for k, (h, c, a, b, rel) in enumerate((("Now: relational graph", "Objects and how they relate", ("bin 11", "C8288C"), ("cabinet 24", "008C82"), "under"),
                                       ("End goal: 3D scene graph", "Each object also has a 3D location", ("bin 11", "C8288C"), ("cabinet 24", "008C82"), "under"))):
    x = .4 + k * 5; head(g, x, 3.55, 3.8, h); u, v = chip(g, x, 3.97, *a, 1.3), chip(g, x + 2.5, 3.97, *b, 1.3)
    e = g.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, u.left + u.width, u.top + u.height // 2, v.left, v.top + v.height // 2); e._connect_begin_to(u, RIGHT); e._connect_end_to(v, LEFT); style(e, rel); e.name = "Link"
    text(g, x + 1.3, 3.87, 1.2, .2, "under", 11, align=PP_ALIGN.CENTER, name="Relation")
    if k == 1:
        for q, w in ((x, 1.3), (x + 2.5, 1.3)): text(g, q, 4.31, w, .2, "(x, y, z)", 12, ORANGE, True, PP_ALIGN.CENTER, "3D location")
    text(g, x, 4.6, 3.8, .3, c, 13, name="Caption")
    if k: arrow(g, x - .73, 3.96, .26, .34)
g.notes_slide.notes_text_frame.text = ("The end goal is a 3D scene graph: every object has a label, its relations to other objects, and a 3D location. We start with the relational part: which objects are there and how they relate. "
    "Locations are the next stage and are not in the current output. The main use is labeling: scene graphs made automatically from ordinary video can help label datasets for training other models, for example robots that must know what is around them and how things are arranged. "
    "So far we test on static indoor scenes from ScanNet; dynamic scenes come later.")

# 1. input and output
s1 = new("Input & Output", "We follow one ScanNet scene through the whole pipeline: scene0482_00, a copy room, 35 seconds, 70 sampled frames. "
         "The frames are the only input. The graph on the right is part of the real output: the 8 objects around the desk. Walls and the rest of the room are left out to keep it readable; the full graph has 73 nodes and 104 relations. "
         "Numbers are object IDs. Arrows go from subject to object, e.g. paper 19 is on cabinet 24. Next to has no direction.")
head(s1, .4, 1.3, 4, "Input: RGB video only")
for k, (f, t) in enumerate(((5, "2.5 s"), (13, "6.5 s"), (25, "12.5 s"), (45, "22.5 s"))):
    x, y = .4 + (k % 2) * 2.08, 1.68 + (k // 2) * 1.58; pic(s1, f"rgb_{f:03d}.jpg", x, y, 2.0, f"Video frame at {t}")
arrow(s1, 4.65, 3.02, .28, .38)
head(s1, 5.15, 1.3, 4.45, "Output: objects and their relations"); graph(s1, 5.15, 1.68, 4.45, 2.75, .84); legend(s1, 5.75, 4.6)

# 2. overview (the deck's empty Approach slide)
s2 = new("Approach", "Three steps for every sampled frame: detect, track, relate. The relations from all frames are then merged into one graph. All models are used as released, with no training or fine-tuning. Detection and relations are one VLM call each per frame. ScanNet depth, poses and 3D annotations are only used for evaluation.", approach)
cw, g = 1.6, .3
for k, (t, f, b) in enumerate((("Video", "rgb_013.jpg", "One RGB frame every 0.5 s"), ("1. Detect", "masks_013.jpg", "Qwen3.8-27B names objects, SAM 3 outlines them"),
                               ("2. Track", "warp_013.jpg", "WAFT optical flow keeps the same ID across frames"), ("3. Relate", "tagged_013.jpg", "Qwen3.8-27B states relations between tagged objects"),
                               ("Scene graph", None, "Relations stated in 2 or more frames form the graph"))):
    x = .4 + k * (cw + g); head(s2, x, 1.45, cw, t)
    if f: pic(s2, f, x, 1.83, cw, f"{t}: real output for one frame")
    else: graph(s2, x + .02, 1.83, cw - .04, 1.2, .17, .17, labels=False, lw=1.25)
    text(s2, x, 3.17, cw, .95, b, 14, name="Step text")
    if k < 4: arrow(s2, x + cw + .06, 2.31, .18, .24)
text(s2, .4, 4.7, 9.2, .3, [[("Training-free: ", True, ORANGE), ("every model is pretrained, and no depth or 3D data is used.", False, TEXT)]], 16, name="Takeaway")


def three(s, cols):
    for k, (h, f, c, alt) in enumerate(cols): x = .4 + k * 3.17; head(s, x, 1.3, 2.86, h); pic(s, f, x, 1.68, 2.86, alt); text(s, x, 3.94, 2.86, .45, c, 13, name="Caption")
    for x in (3.325, 6.495): arrow(s, x, 2.62, .18, .26)


# 3. detect (the deck's blank slide)
s3 = new("Step 1: Detect Objects", "The VLM gets one frame and this request: list every object, with a short name and a bounding box. SAM 3 then turns each box into a pixel mask. "
         "In this frame the VLM returned 14 boxes. Four cabinet handles (white boxes) were dropped because their masks are under 1500 pixels, so 10 objects remain. "
         "Names can change between frames: the papers on the printer are called book here, but the graph uses the most common name, paper.", blank)
three(s3, (("Input frame", "rgb_013.jpg", "Frame 13 of the video (6.5 s)", "Input frame 13"), ("VLM: names and boxes", "boxes_013.jpg", "Qwen3.8-27B lists every object, in one call per frame", "Boxes and names from the VLM"),
           ("SAM 3: masks", "masks_013.jpg", "Each box becomes a mask of that object", "Masks from SAM 3")))
text(s3, .4, 4.7, 9.2, .3, [[("This frame: ", True, ORANGE), ("14 boxes, 10 objects kept. The 4 handles (white boxes) are too small.", False, TEXT)]], 16, name="Takeaway")

# 4. track
NOTES4 = ("Frame 12 already has object IDs. WAFT estimates where every pixel moves between frame 12 and frame 13, half a second later. We move each old mask along the flow and compare it with the new masks. "
         "Pairs are matched one to one by overlap (IoU); a match needs at least 0.3. Here all 10 objects keep their ID. Overlaps: printer 0.99, bin 0.94, cabinet 0.87, paper 0.76. "
         "The paper is lower because part of it was outside frame 12. An object that was missed is still matched if it was last seen up to 3 frames ago; otherwise it gets a new ID.")
def track(title_notes, flow):
    s = new("Step 2: Track Objects", title_notes)
    three(s, (("Frame 12: known IDs", "ids_012.jpg", "Every object already has a number", "Frame 12 with object IDs"), flow,
              ("Frame 13: compare", "warp_013.jpg", "Color: old mask, moved by the flow. White line: new mask", "Warped masks of frame 12 on frame 13 with new mask outlines")))
    text(s, .4, 4.7, 9.2, .3, [[("Overlap of 0.3 or more keeps the ID: ", True, ORANGE), ("printer 7 = 0.99, bin 11 = 0.94, paper 19 = 0.76", False, TEXT)]], 16, name="Takeaway")
track(NOTES4, ("WAFT: pixel motion", "flow_012.jpg", "Arrows show where pixels move by frame 13", "Optical flow from frame 12 to 13, drawn as arrows"))

# 5. relate
s5 = new("Step 3: Relate Objects", "The left picture is exactly what the VLM sees: the frame with a numbered tag per object. It answers with relations from a fixed list: on, under, inside, next to. In this frame it stated 13 relations; 7 are shown. "
         "Answers from all frames are then merged. A relation stays in the graph if it was stated in at least 2 frames, so one-off answers are dropped. All 13 from this frame were kept. An example that was dropped: paper 19 on cabinet 25, stated in one frame only. "
         "One pair can have two relations, e.g. the bin is both under and next to the cabinet.")
head(s5, .4, 1.3, 2.8, "What the VLM sees"); pic(s5, "tagged_013.jpg", .4, 1.68, 3.0, "Frame 13 with numbered tags, as sent to the VLM"); text(s5, .4, 4.03, 3.0, .3, "Frame 13 with one tag per object", 13, name="Caption")
arrow(s5, 3.47, 2.68, .18, .26); head(s5, 3.75, 1.3, 1.9, "What it answers")
rel = {"on": ORANGE, "under": "222222", "next to": GREY}
text(s5, 3.75, 1.7, 1.95, 2.4, [[(a + " ", False, TEXT), (r, True, rel[r]), (" " + b, False, TEXT)] for a, r, b in (("paper 19", "on", "cabinet 24"), ("book 26", "on", "cabinet 24"), ("paper 20", "on", "printer 7"),
     ("printer 7", "on", "floor 21"), ("bin 11", "under", "cabinet 24"), ("bin 11", "next to", "printer 7"), ("book 26", "next to", "book 30"))] + [[("... and 6 more", False, GREY)]], 13, after=3, name="VLM relations")
arrow(s5, 5.77, 2.68, .18, .26); head(s5, 6.05, 1.3, 3.55, "Merged scene graph"); graph(s5, 6.05, 1.68, 3.55, 2.4, .74, .27, 10); legend(s5, 6.25, 4.24)
text(s5, .4, 4.7, 9.2, .3, [[("Kept if stated in 2 or more frames: ", True, ORANGE), ("one-off answers are dropped", False, TEXT)]], 16, name="Takeaway")

# results slides (pictures and the extra-object count: make_eval_images.py; numbers: evals/vlm_sam_eval/results/results.md)
def table(s, x, y, widths, rows, rh, hh=.34, bold=(), size=13):
    """rows[0] = header; a cell (text, small text) becomes two lines; bold = (row, column) cells in orange"""
    sh = s.shapes.add_table(len(rows), len(widths), I(x), I(y), I(sum(widths)), I(hh + rh * (len(rows) - 1))); sh.name = "Results table"; t = sh.table
    sh._element.graphic.graphicData.tbl.tblPr.find(qn("a:tableStyleId")).text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"       # no style, no grid
    for k, w in enumerate(widths): t.columns[k].width = I(w)
    for r, row in enumerate(rows):
        t.rows[r].height = I(rh if r else hh)
        for c, v in enumerate(row):
            q = t.cell(r, c); q.vertical_anchor = MSO_ANCHOR.MIDDLE; q.margin_left = q.margin_right = I(.08); q.margin_top = q.margin_bottom = I(.02)
            q.fill.solid(); q.fill.fore_color.rgb = rgb(ORANGE if r == 0 else "F3E6DC" if r == 1 else "FFFFFF" if r % 2 else "F5F5F5"); f = q.text_frame
            for j, (a, sz, b, col) in enumerate([(v, size, r == 0 or (r, c) in bold, "FFFFFF" if r == 0 else ORANGE if (r, c) in bold else TEXT)] if isinstance(v, str) else [(v[0], size, c == 0 or (r, c) in bold, ORANGE if (r, c) in bold else TEXT), (v[1], 11, False, "5F5F5F")]):
                u = f.paragraphs[0] if j == 0 else f.add_paragraph(); u.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
                if a: z = u.add_run(); z.text = a; z.font.size = Pt(sz); z.font.bold = b; z.font.name = "Calibri"; z.font.color.rgb = rgb(col)


r1 = new("Experiment Setup", "We test on 50 ScanNet scenes, real rooms filmed with a handheld camera. A scene lasts 56 seconds on average (18 seconds to 2.5 minutes) and has 26 labeled objects (5 to 102), counting objects that are clearly visible in at least one frame. Walls, floors and ceilings are not counted. "
         "ScanNet labels only part of what is in a room. Our baseline also finds about 2.2 objects per frame that have no ScanNet label of their own, next to 5.5 labeled objects per frame. Examples are books, boxes, bottles, papers and chairs in the back rows. It varies a lot by scene, from 0 to about 10 per frame. "
         "The picture is a cluttered example: 6 labeled objects and 13 extra ones. The extra count was made automatically from 1,000 frames: masks on unlabeled areas, or small objects on top of a labeled one, without furniture parts such as drawers. We looked at a random sample and most were real objects, but a few were wrong. "
         "\n\nWe only score objects that ScanNet labels. ScanNet leaves many real objects unlabeled, and our baseline finds about 2.2 of these per frame, so counting them as mistakes would be unfair. The downside is that false detections don't show up in our scores: if the pipeline outlines something that isn't a real object, it costs nothing. "
         "So these results tell us how many of the labeled objects we find, not how often the pipeline is right. This matters most when comparing methods, because every modification only adds masks to the baseline. Its \"Found\" score can go up but never down, even if some of the added masks are wrong. Checking those extra detections takes human grading.")
head(r1, .4, 1.3, 3.3, "50 ScanNet scenes")
for k, (n, t) in enumerate((("56 s", "of video per scene on average"), ("26", "labeled objects per scene on average"), ("0.5 s", "between sampled frames"))):
    text(r1, .4, 1.78 + k * .88, 1.1, .5, n, 28, ORANGE, True, name="Number"); text(r1, 1.55, 1.83 + k * .88, 2.0, .5, t, 14, name="Number text")
for x, f, h, c, alt in ((4.1, "eval_gt.jpg", "ScanNet labels", "6 labeled objects in this frame", "Objects labeled in ScanNet, in blue"), (6.95, "eval_extra.jpg", "Extra objects we find", "13 extra in the same frame", "Objects found by the baseline without a ScanNet label, in orange")):
    head(r1, x, 1.3, 2.65, h); pic(r1, f, x, 1.66, 2.65, alt); text(r1, x, 3.7, 2.65, .25, c, 13, name="Caption")
text(r1, 4.1, 4.0, 1.2, .6, "+2.2", 32, ORANGE, True, name="Extra objects per frame")
text(r1, 5.3, 4.05, 4.3, .5, "extra objects per frame on average that ScanNet does not label (it labels 5.5 per frame)", 14, name="Extra objects text")
text(r1, .4, 4.75, 9.2, .3, [[("Scoring: ", True, ORANGE), ("only objects labeled in ScanNet count, not any extra objects", False, TEXT)]], 16, name="Takeaway")

def tried(title, notes, methods, pics, metrics, question, steps=None):
    """methods on the left; pictures and the two metrics on the right. steps = heading: the pictures are steps, joined by arrows"""
    X, G = (4.05, .2) if steps else (4.85, .15); pw = (9.6 - X - G * (len(pics) - 1)) / len(pics); y = 1.68 if steps else 1.38; mw = (9.6 - X - .2) / 2
    q = new(title, "\n\n".join(notes)); head(q, .4, 1.3, 4.1, "Baseline and 4 variants")
    for k, (n, d_) in enumerate(methods): text(q, .4, 1.7 + k * .57, X - .55, .5, [[(n, True, TEXT)], [(d_, False, "5F5F5F")]], 14, name="Method")
    if steps: head(q, X, 1.3, 5.5, steps)
    for k, (f, c, alt) in enumerate(pics):
        x = X + k * (pw + G); pic(q, f, x, y, pw, alt); text(q, x, y + pw * .75 + .04, pw, .42 if steps else .22, c, 12, name="Caption")
        if steps and k: arrow(q, x - G + .03, y + pw * .375 - .1, .14, .2)
    for k, (n, d_) in enumerate(metrics): x = X + k * (mw + .2); head(q, x, 3.58, mw, n); text(q, x, 3.9, mw, .7, d_, 14, name="Metric")
    text(q, .4, 4.75, 9.2, .3, [[("Question: ", True, ORANGE), (question, False, TEXT)]], 16, name="Question"); return q


def results(title, notes, widths, rows, bold, lead, rest):
    q = new(title, "\n\n".join(notes)); table(q, .4, 1.35, widths, rows, .5, .46, bold, 16)
    text(q, .4, 4.75, 9.2, .3, [[(lead, True, ORANGE), (rest, False, TEXT)]], 16, name="Takeaway"); return q


# detection (numbers: evals/vlm_sam_eval/results/results.md)
m2 = tried("Detection: What We Tried", (
         "Question: the baseline misses some objects. Which change helps it find more of them?",
         "Setup: 1,000 frames, 20 evenly spaced per scene, with 5,474 labeled object views. An object view is one labeled object in one frame, at least 1,500 pixels. All methods use Qwen3.8-27B as the VLM and SAM 3 for masks, and start from the same baseline masks. Each variant only adds masks.",
         "Baseline: one VLM call lists every object with a name and a bounding box. SAM 3 turns each box into a mask. Masks under 1,500 pixels and duplicates are dropped.",
         "Recheck lost objects: WAFT tracking links objects from frame t-1 to frame t, 0.5 seconds later. If an object was tracked in t-1 but has no match in t, the VLM gets both frames, with the lost objects tagged in t-1. It says whether each one is still visible and gives a box, and SAM 3 makes the mask. The call is only made when something was lost.",
         "Second call: the boxes from the first answer are drawn on the frame in yellow. The VLM is asked to list every object that does not have a box yet.",
         "Zoom tiles: the frame is cut into 4 overlapping crops, each 60% of the width and height, enlarged 2 times. The VLM gets the detection prompt on each crop, so 4 extra calls. Boxes cut off by an inner crop edge are dropped.",
         "WAFT fill: the baseline masks from frames t-1 and t+1 are warped into frame t with WAFT optical flow. A warped mask is added, with its name, if it overlaps every baseline mask in t with IoU below 0.3. There is no extra VLM call, but it needs the next frame, so live use would lag by 0.5 seconds.",
         "Pictures, left to right: in this frame the VLM did not list the dark table, so it has no mask. In the next frame, 0.5 seconds later, the table is found. The white arrows are the real WAFT flow: where each point of the table sits in our frame, about 48 pixels away. Moving the mask along the arrows puts it on the table in our frame. The moved mask overlaps no baseline mask there (highest IoU 0.02, the limit is 0.3), so it is added with the name table. The same is done with the frame before. The blue chair is also moved over, but it matches a mask that is already there (IoU 0.98), so it is not added twice.",
         "Found: the share of object views where some mask overlaps the object with IoU above 0.5. Because variants only add masks, Found can only go up.",
         "Right name: the share of found objects with the correct class. Names are mapped to the 40 NYU40 classes, so couch and sofa count as the same; catch-all classes such as other furniture are left out."),
     (("Baseline", "One VLM call, then a SAM 3 mask per box"), ("+ Recheck lost objects", "Lost since the last frame: ask the VLM"), ("+ Second call", "Ask the VLM what it missed"),
      ("+ Zoom tiles", "Ask again on 4 zoomed-in crops"), ("+ WAFT fill", "Copy missed objects from nearby frames")),
     (("eval_base.jpg", "This frame: the table is missed", "Baseline masks in this frame, in blue: the table is missed"),
      ("fill_next.jpg", "Next frame: found. Arrows: WAFT motion", "Next frame, 0.5 s later: the table is found, in orange; arrows show how WAFT moves it into this frame"),
      ("eval_fill.jpg", "This frame: moved mask is added", "This frame again: the table mask moved by WAFT is added, in orange")),
     (("Found", "Labeled objects that a mask covers (IoU above 0.5)"), ("Right name", "Found objects with the correct name")), "which change helps the baseline find more objects?", "Example: how WAFT fill works")
r2 = results("Detection: Results", (
         "Columns: Found is the share of labeled object views that a mask covers. Gain is the change in Found over the baseline in percentage points, with a 95% confidence interval from bootstrapping over scenes. Right name is the share of found objects with the correct name. Calls/frame is the average number of VLM calls per frame.",
         "Results: none of the ranges include zero, so all four gains are larger than the noise between scenes. WAFT fill gains the most, 1.5 points more than rechecking lost objects (0.8 to 2.0). Its cost is slightly worse names: 1.6 points below the baseline (0.9 to 2.4). Second call and zoom tiles gain only about 2.5 points.",
         "Zoom tiles help small objects most: +4.1 points under 5,000 pixels, but +0.8 above 20,000.",
         "Recheck lost objects averages 1.9 calls and not 2, because the extra call is only made when something was lost.",
         "Limit: we did not measure how many wrong masks each variant adds, because extra objects cannot be checked against ScanNet."),
     (3.0, 1.3, 2.2, 1.4, 1.3), (("Method", "Found", "Gain (95% CI)", "Right name", "Calls/frame"), ("Baseline", "58.5%", "–", "81.5%", "1"), ("+ Recheck lost objects", "65.1%", "+6.5 (5.5 to 7.7)", "80.8%", "1.9"),
      ("+ Second call", "61.1%", "+2.5 (1.9 to 3.3)", "81.4%", "2"), ("+ Zoom tiles", "61.3%", "+2.7 (2.1 to 3.5)", "81.3%", "5"), ("+ WAFT fill", "66.5%", "+8.0 (7.0 to 9.1)", "79.9%", "1")),
     {(5, 1), (5, 2)}, "WAFT fill finds the most: ", "+8 points over the baseline, with no extra VLM calls")

# tracking (numbers: evals/permanence_eval/results/results.md)
m3 = tried("Tracking: What We Tried", (
         "Question: does each real object keep one ID through the whole video, and does each ID stay on one object? IDs per object measures the first part, purity the second. Both are measured over the whole video, not only when an object comes back. Objects that leave the view and return are the hard case, and that is where the methods differ.",
         "Setup: the same 50 ScanNet scenes, now with every sampled frame: 5,579 frames, one every 0.5 seconds. All methods get exactly the same detections from the VLM + SAM baseline and the same WAFT linking between nearby frames. They differ only in how an object that was lost gets its old ID back, so any difference in the scores comes from that step.",
         "Baseline: WAFT moves the old mask into the new frame, and an overlap of at least 0.3 keeps the ID. This works for objects missing for up to 3 frames (1.5 seconds). After that, a returning object gets a new ID.",
         "Longer gap: the same, but for up to 8 frames (4 seconds).",
         "Ask VLM: when a detection has no match, the VLM sees it next to up to 4 recently seen objects of the same type and says which one it is, or that it is new.",
         "DINOv2: compare the image crop of the object with all earlier objects using DINOv2 features, and take the most similar one if the similarity is at least 0.60. The threshold was picked on 20 separate development scenes. No VLM calls.",
         "DINOv2 + VLM: DINOv2 picks the 4 most similar earlier objects of any type, then the VLM decides.",
         "Pictures: the table is detected at 2.5 seconds, is later out of view for about 12 seconds, and is detected again at 21 seconds. The baseline gives it a new ID. DINOv2 + VLM gives it its old ID.",
         "How we score: ScanNet gives every labeled object a fixed ID for the whole scene. A detection is matched to a labeled object if their masks overlap with IoU above 0.5. That gives 18,736 matched detections. We then compare our IDs with ScanNet's IDs. Objects we did not detect and objects ScanNet does not label are not counted, so this measures tracking, not detection.",
         "IDs per object: how many different IDs one real object gets. The ideal is 1. A higher number means the same object shows up several times in the scene graph. Example: a chair that gets ID 5, then ID 12 when it comes back, has 2 IDs. It misses the opposite mistake, two objects sharing one ID.",
         "Purity: for each ID, find the real object it is on most often. Purity is the share of detections that are on their ID's main object. The ideal is 100%. A lower number means different objects were mixed up under one ID. Example: ID 5 is on chair A in 8 frames and on chair B in 2 frames, so its purity is 80%. Purity misses duplicates: a new ID for every detection would score 100%. That is why we show the two together.",
         "Details: both metrics only use IDs seen in at least 2 frames, as in the pipeline. An ID counts for its main object, and IDs per object is averaged over objects that have at least one ID."),
     (("Baseline", "WAFT links gaps of up to 3 frames (1.5 s)"), ("+ Longer gap", "WAFT links gaps of up to 8 frames (4 s)"), ("+ Ask VLM", "Is it a recently seen object of the same type?"),
      ("+ DINOv2", "Match the most similar earlier object"), ("+ DINOv2 + VLM", "DINOv2 picks 4 similar objects, VLM decides")),
     (("track_before.jpg", "Table in view at 2.5 s", "The table before it leaves the view, in blue"), ("track_back.jpg", "Baseline: new ID at 21 s", "The table when it is back in view, in orange: the baseline gives it a new ID")),
     (("IDs/object (ideal: 1)", "Higher means duplicates: one chair gets IDs 5 and 12"), ("Purity (ideal: 100%)", "Lower means mix-ups: ID 5 covers two different chairs")), "does each object keep one ID, and does each ID stay on one object?")
r3 = results("Tracking: Results", (
         "Columns: IDs/object is how many IDs one real object gets; 1 is ideal. Change is how much it drops from the baseline; the range in brackets is the size of the drop, a 95% confidence interval from bootstrapping over scenes. Purity is the share of detections that are on their ID's main object; 100% is ideal. Calls/frame is the average number of VLM calls per frame, including the one detection call that every method needs.",
         "Results: the baseline almost never mixes up objects (98.5% purity) but gives each object 2.65 IDs. Every method that reconnects lost objects lowers the duplicates and also lowers purity. DINOv2 alone has the fewest duplicates and the most mix-ups. Adding the VLM brings purity up by 6.0 points (2.9 to 10.0), for 0.18 more IDs per object (0.11 to 0.25).",
         "Which one we use: DINOv2 alone goes into the final pipeline. It has the fewest duplicates and needs no extra VLM calls. The cost is the lowest purity: it merges different objects more often. DINOv2 + VLM is the alternative if mix-ups matter more; it needs 2.4 extra VLM calls per frame.",
         "Purity with 95% confidence intervals: baseline 98.5% (97.4 to 99.2), longer gap 97.4% (96.2 to 98.3), ask VLM 91.2% (89.6 to 92.7), DINOv2 80.4% (75.5 to 84.9), DINOv2 + VLM 86.4% (83.8 to 88.9)."),
     (2.8, 1.35, 2.45, 1.25, 1.35), (("Method", "IDs/object", "Change (95% CI)", "Purity", "Calls/frame"), ("Baseline", "2.65", "–", "98.5%", "1"), ("+ Longer gap", "2.48", "−0.16 (0.12 to 0.20)", "97.4%", "1"),
      ("+ Ask VLM", "2.04", "−0.61 (0.47 to 0.75)", "91.2%", "3.1"), ("+ DINOv2", "1.53", "−1.12 (0.91 to 1.33)", "80.4%", "1"), ("+ DINOv2 + VLM", "1.71", "−0.94 (0.74 to 1.13)", "86.4%", "3.4")),
     {(4, 1), (4, 2), (1, 3)}, "Trade-off: ", "reconnecting lost objects means fewer duplicate IDs, but more mix-ups")

# final scene graph. TO FILL IN: X scenes, how we grade, the metrics, the numbers and the takeaway
def todo(s, x, y, w, h, t):
    b = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, I(x), I(y), I(w), I(h)); b.fill.background(); b.line.color.rgb = rgb("9A9A9A"); b.line.width = Pt(1); b.line.dash_style = MSO_LINE.DASH; b.name = "To fill in"
    f = b.text_frame; f.word_wrap = True; f.vertical_anchor = MSO_ANCHOR.MIDDLE; q = f.paragraphs[0]; q.alignment = PP_ALIGN.CENTER; u = q.add_run(); u.text = t; u.font.size = Pt(14); u.font.name = "Calibri"; u.font.color.rgb = rgb(GREY)


m4 = new("Scene Graph: What We Tried", "\n\n".join((
         "Question: do the best changes from the detection and tracking tests also give a better final scene graph?",
         "Baseline: the pipeline from the first slides, unchanged.",
         "Best version: the baseline plus WAFT fill, which found the most objects in the detection test, plus DINOv2, which gave the fewest duplicate IDs in the tracking test. Neither needs extra VLM calls for detection or tracking. The relation step is the same in both versions.",
         "How we grade: TO FILL IN. Replace X with the number of scenes.",
         "Example: scene0318_00, a 15-second video with two chairs and one table. Both versions start from the same detections. The pictures are 2 seconds apart (5.5 and 7.5 seconds). The baseline gives the one table three IDs: 7, 8 and 10. The best version keeps ID 7.",
         "The graphs below the pictures are the real outputs, without walls and floor. Every line is a next to relation. The baseline has 7 objects for 2 chairs and 1 table. The best version has 4: the table is right, but one chair still has two IDs. This is one example that shows the effect well, not a typical score.")))
head(m4, .4, 1.3, 3.3, "Two versions")
for k, (n, t) in enumerate((("Baseline", "The pipeline without changes"), ("+ WAFT fill + DINOv2", "The change we chose from each test"))): text(m4, .4, 1.68 + k * .57, 3.3, .5, [[(n, True, TEXT)], [(t, False, "5F5F5F")]], 14, name="Method")
head(m4, .4, 2.98, 3.3, "How we grade"); text(m4, .4, 3.34, 3.3, .25, [[("X scenes", True, ORANGE), (", graded by people", False, TEXT)]], 14, name="Scenes graded"); todo(m4, .4, 3.68, 3.2, .85, "[How we grade]")
CH, TB = "1E6FA8", ORANGE
for x, h, pics, cap, nodes, edges, cnt in (
        (4.05, "Baseline", ("graph_a.jpg", "graph_b_base.jpg"), "One table gets IDs 7, 8 and 10",
         {1: ("chair", .12, 0), 5: ("chair", .375, 0), 11: ("chair", .63, 0), 9: ("chair", .88, 0), 7: ("table", .2, 1), 10: ("table", .5, 1), 8: ("table", .8, 1)}, ((1, 5), (1, 7), (5, 7), (5, 8), (5, 10), (5, 11), (9, 8), (11, 10)), "7 objects for 2 chairs and 1 table"),
        (6.95, "+ WAFT fill + DINOv2", ("graph_a.jpg", "graph_b_best.jpg"), "The table keeps ID 7",
         {1: ("chair", .2, 0), 5: ("chair", .5, 0), 9: ("chair", .8, 0), 7: ("table", .5, 1)}, ((1, 5), (1, 7), (5, 7), (9, 7)), "4 objects for 2 chairs and 1 table")):
    head(m4, x, 1.3, 2.65, h); sh = {}
    for k, f in enumerate(pics): pic(m4, f, x + k * 1.35, 1.68, 1.3, f"{h}: the table with its ID, frame {k + 1} of 2")
    text(m4, x, 2.7, 2.65, .22, cap, 12, name="Caption")
    for k, (t, u, v) in nodes.items(): b = chip(m4, x + u * 2.65 - .31, 3.1 + v * .88, f"{t} {k}", CH if t == "chair" else TB, .62); b.height = I(.28); b.text_frame.paragraphs[0].runs[0].font.size = Pt(11); sh[k] = b
    for a, b in edges:
        c = m4.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, 0, 0, 0, 0); q, w = sh[a], sh[b]; same = nodes[a][2] == nodes[b][2]; c._connect_begin_to(q, RIGHT if same else BOT); c._connect_end_to(w, LEFT if same else TOP)
        c.begin_x, c.begin_y, c.end_x, c.end_y = (q.left + q.width, q.top + q.height // 2, w.left, w.top + w.height // 2) if same else (q.left + q.width // 2, q.top + q.height, w.left + w.width // 2, w.top); style(c, "next to", 1.5); c.name = f"{a} next to {b}"
    text(m4, x, 4.34, 2.65, .22, cnt, 12, bold=True, name="Object count")
text(m4, .4, 4.75, 9.2, .3, [[("Question: ", True, ORANGE), ("do the best changes from each test also give a better scene graph?", False, TEXT)]], 16, name="Question")

r4 = new("Scene Graph: Results", "TO FILL IN: the metric names, the numbers, the number of scenes (X) and the takeaway. Say what each metric means, how many scenes were graded and by how many people, and whether the difference is larger than the spread between scenes.")
table(r4, .4, 1.35, (3.2, 2.0, 2.0, 2.0), (("Method", "[Metric 1]", "[Metric 2]", "[Metric 3]"), ("Baseline", "", "", ""), ("+ WAFT fill + DINOv2", "", "", "")), .6, .46, (), 16)
text(r4, .4, 3.2, 9.2, .3, [[("X scenes", True, ORANGE), (", graded by people", False, TEXT)]], 14, name="Scenes graded")
text(r4, .4, 4.75, 9.2, .3, [[("Takeaway: ", True, ORANGE), ("[to fill in]", False, GREY)]], 16, name="Takeaway")

c5 = new("Conclusions & Next Steps", "\n\n".join((
         "Conclusions: the pipeline builds a scene graph from plain RGB video using only pretrained models. We tested each step on 50 ScanNet scenes.",
         "Detection: WAFT fill raises the share of labeled objects found from 58.5% to 66.5%, with no extra VLM calls. Names get slightly worse, 81.5% to 79.9%.",
         "Tracking: DINOv2 lowers the number of IDs per object from 2.65 to 1.53. Purity drops from 98.5% to 80.4%, so different objects are merged more often.",
         "Scene graph: TO FILL IN from the results slide. The two changes were tested separately so far; the graded scene graphs show how they work together.",
         "Next steps: first, fewer mix-ups, since that is the main cost of DINOv2. Asking the VLM to confirm a match already brought purity back up to 86.4%, for 2.4 extra VLM calls per frame. Second, a 3D location for every object, which is the end goal from the start of the talk. Third, dynamic scenes: ScanNet rooms are static, so objects and people that move are not tested yet.")))
for x, h, rows in ((.4, "Conclusions", (("No training needed", "Pretrained models turn RGB video into a scene graph"), ("WAFT fill finds more objects", "58.5% to 66.5%, with no extra VLM calls"), ("DINOv2 cuts duplicate IDs", "2.65 to 1.53 per object, but purity drops to 80.4%"), ("Final scene graph", "[to fill in]"))),
                   (5.2, "Next steps", (("Fewer mix-ups", "Reconnect objects without merging different ones"), ("3D scene graph", "Add a 3D location to every object"), ("Dynamic scenes", "Handle people and objects that move")))):
    head(c5, x, 1.3, 4.4, h)
    for k, (n, t) in enumerate(rows): text(c5, x, 1.75 + k * .7, 4.4, .6, [[(n, True, TEXT)], [(t, False, GREY if t[0] == "[" else "5F5F5F")]], 14, name="Point")
text(c5, .4, 4.75, 9.2, .3, [[("Takeaway: ", True, ORANGE), ("WAFT fill and DINOv2 help without training or extra VLM calls, but DINOv2 adds mix-ups", False, TEXT)]], 16, name="Takeaway")

# section slide in front of the experiments
d = new("Experiments", "The experiments have one purpose: for each step of the pipeline, measure how well the baseline works, then test whether possible improvements help. The baseline is the pipeline we just walked through. "
        "Detection and tracking are each tested on their own, so we can see which step causes errors and which change fixes them. The final scene graph, the output of all steps together, is graded by people.")
place(d.shapes.title, .3, 1.15, 9.4, .75); d.shapes.title.text_frame.paragraphs[0].runs[0].font.size = Pt(40)
text(d, .4, 1.98, 9.2, .4, [[("Purpose: ", True, ORANGE), ("evaluate the baseline and possible improvements at each step", False, TEXT)]], 20, name="Purpose")
for k, (h, q, b) in enumerate((("1. Detect", "Does it find and name objects?", "Baseline + 4 variants"), ("2. Track", "Do objects keep their ID?", "Baseline + 4 variants"), ("Final scene graph", "Is the full output correct?", "Graded by people"))):
    x = .4 + k * 3.17; b_ = d.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, I(x), I(2.85), I(2.86), I(1.45)); b_.adjustments[0] = .06; b_.fill.solid(); b_.fill.fore_color.rgb = rgb("F3E6DC"); b_.line.fill.background(); b_.name = "Card"
    head(d, x + .18, 3.0, 2.5, h); text(d, x + .18, 3.38, 2.55, .3, q, 14, name="Question"); text(d, x + .18, 3.8, 2.55, .3, b, 14, bold=True, name="Comparison")
    if k: arrow(d, x - .245, 3.44, .18, .26)

L = prs.slides._sldIdLst; e = list(L)                                                # order: title, goal, the pipeline slides, the results slides, conclusions, related work
for k in (0, 1, 5, 2, 3, 6, 7, 16, 8, 9, 10, 11, 12, 13, 14, 15, 4): L.append(e[k])
prs.save(OUT); print(OUT)
