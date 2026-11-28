"""Teammate summary PDF (2 text pages + figures) -> out/flowgraph_summary.pdf"""
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from common import OUT

ss = getSampleStyleSheet()
B = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=12.5, spaceAfter=4)
H1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=16, leading=19, spaceAfter=2)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=11.5, spaceBefore=7, spaceAfter=3)
C = ParagraphStyle("c", parent=B, fontSize=8, leading=10, textColor=colors.HexColor("#444444"), spaceAfter=6)
BL = ParagraphStyle("bl", parent=B, leftIndent=12, bulletIndent=2, spaceAfter=2)
V = OUT / "viz"
WD = 7.1 * inch


def img(p, wd=WD):
    from PIL import Image as PI
    w, h = PI.open(p).size
    return Image(str(p), width=wd, height=wd * h / w)


def bl(t):
    return Paragraph(t, BL, bulletText="•")


s = []
s += [Paragraph("Scene graphs from RGB-D video: first test of the segmentation, scene-flow and VLM models", H1),
      Paragraph("Results of the first run of the three models", C)]

s += [Paragraph("1. Goal and setup", H2),
      Paragraph("Check that each of the three models runs on an A100 node and gives usable output for the actual task: "
                "turning an RGB-D video into objects with consistent identities and relations. Test data is one SceneNN "
                "indoor scene (005): 24 consecutive RGB-D frames at 2 fps with camera poses and ground-truth instance masks. "
                "One model was used per component, with no fallbacks: <b>Grounding DINO (base) + SAM (ViT-base)</b> for "
                "segmentation, <b>ZeroMSF</b> for scene flow, and <b>Qwen3.8-27B</b> as the VLM. "
                "I could not find the Foundation Flow model the professor was talking about, so I used ZeroMSF, "
                "a pretrained scene-flow model, instead.", B)]

rows = [["Component", "Model", "Main result"],
        ["Segmentation", "Grounding DINO base + SAM", "93% of masks are real objects, 33% of ground-truth objects found"],
        ["Scene flow", "ZeroMSF (CVPR 2025)", "3D error 0.070 m vs 0.193 m for no motion"],
        ["Object identity", "ZeroMSF flow + depth", "Warped mask overlaps same object: IoU 0.55 vs 0.32 with no motion"],
        ["Relations", "Qwen3.8-27B", "Same object pair keeps same relation across consecutive frames in 91% of cases"]]
t = Table([[Paragraph(c, B) for c in r] for r in rows], colWidths=[1.1 * inch, 1.8 * inch, 4.2 * inch])
t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dde6f0")), ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                       ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
s += [Paragraph("2. Results at a glance", H2), t]

s += [Paragraph("3. Segmentation: why DINO + SAM", H2),
      Paragraph("The scene graph needs <i>named</i> objects (lamp, desk, chair) as nodes. Neither model gives that alone. "
                "<b>Grounding DINO</b> is an open-vocabulary detector: given a list of words it returns a labelled box for each match, "
                "but its boxes are rough. <b>SAM</b> produces precise masks, but it has no notion of names: it only segments what it is "
                "pointed at (or, run without prompts, returns hundreds of unlabelled regions including wall and floor patches). "
                "DINO therefore decides <i>what and where</i>, and SAM turns each box into a clean mask that the later stages use.", B),
      Paragraph("I tried three different vocabularies for DINO and settled on a fixed 18-word indoor list with a confidence cut that "
                "favours precision (93%), because a false object would feed straight into the VLM's relations. "
                "DINO base was clearly better than tiny (97% vs 75% of masks correct at similar recall). "
                "Recall stays around a third whatever I changed, so it is the main limitation. A future improvement is to grow the fixed list automatically by adding VLM-proposed object names that DINO also detects with high confidence.", B),
      img(V / "seg/003169.jpg", 6.3 * inch),
      Paragraph("Figure 1. Left: DINO + SAM masks with labels and scores. Right: ground-truth instances.", C)]

s += [Paragraph("4. Scene flow: what it is and why we need it", H2),
      Paragraph("<b>Scene flow</b> is the 3D motion of every surface point between two frames: for each pixel in frame A, "
                "how far the corresponding point moved through space (in metres) to reach its place in frame B. "
                "Optical flow is the 2D version (a pixel shift only), and scene flow adds the depth direction. "
                "ZeroMSF is a pretrained model that estimates it zero-shot from two RGB images, with no training on our data.", B),
      Paragraph("<b>Why it matters here:</b> frames are processed separately, so the same physical object must be recognised as the "
                "same node in every frame. Using the depth map, I lift an object's mask into 3D, move it by the predicted flow, and project it "
                "into the next frame. If it lands on the same object there, identity is preserved with no separate tracker. "
                "Being 3D, it also handles objects getting nearer or farther, and later it can separate camera motion from objects "
                "that move themselves (the dynamic-scene goal).", B),
      Paragraph("On this static scene the ground-truth flow is known from camera poses and depth. ZeroMSF's error was 0.070 m against "
                "0.193 m for predicting no motion. For identity, the warped mask overlaps the true object with IoU 0.55 and keeps 84% of "
                "objects (IoU &gt; 0.3), versus 0.32 and 50% with no motion and 0.75 and 95% when warping with the known camera poses "
                "(the upper bound). So flow clearly helps and is below the pose-based reference.", B),
      img(V / "flow/003169_003184.jpg", 6.8 * inch),
      Paragraph("Figure 2. Middle: green = true object outline in the next frame, red = mask moved by predicted flow, blue = mask moved by "
                "camera pose. Right: flow error (dark = small, grey = no ground truth).", C)]

s += [Paragraph("5. VLM relations", H2),
      Paragraph("For each frame, Qwen3.8-27B (via vLLM on 2 A100s) is shown the image and the detected object names and asked for "
                "relations between them (on, next to, in front of, ...). The relations I checked by eye were plausible. "
                "With the final detections, the same object pair kept the same relation across consecutive frames in 21 of 23 cases (91%). "
                "Mislabelled detections from the earlier, smaller DINO model were the main source of errors and are gone. "
                "I only checked relations by eye on a few frames, so there is no accuracy number yet.", B),
      img(V / "vlm/003169.jpg", 4.9 * inch),
      Paragraph("Figure 3. Frame 003169: detected objects and the relations Qwen returned.", C)]

s += [Paragraph("6. Caveats and next steps", H2),
      bl("Recall is probably understated: the ground truth includes wall- and floor-sized instances that no word list names. I have not re-scored without them."),
      bl("One scene, static only, and no ground-truth relations. The flow reference is derived from poses and depth and is noisy."),
      bl("<b>Takeaway:</b> detection recall, not the VLM or flow, is the weak link."),
      bl("<b>Next:</b> re-score excluding wall/floor, try SAM automatic masks with VLM labelling, use flow to filter detections, "
         "test on an RGB-D dataset with moving objects, and compare ZeroMSF with an optical-flow-plus-depth baseline.")]

SimpleDocTemplate(str(OUT / "flowgraph_summary.pdf"), pagesize=letter, leftMargin=0.7 * inch, rightMargin=0.7 * inch,
                  topMargin=0.5 * inch, bottomMargin=0.5 * inch).build(s)
