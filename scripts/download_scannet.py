"""Download selected ScanNet v2 scenes (one scan per space) into the shared resources dir.
Usage: python download_scannet.py SPLIT_FILE [SPLIT_FILE ...]
The user confirmed the ScanNet terms of use, so the interactive prompt of the official script is bypassed.
Aborts if the shared ScanNet dir grows beyond MAX_GB (keeps /work well under the 70% cap)."""
import importlib.util, os, sys, glob

R = "/work/11808/shumera/ls6/flowgraph_shared_resources"
MAX_GB = 150
TYPES = [".sens", ".txt", "_vh_clean_2.ply", "_vh_clean_2.labels.ply", "_vh_clean.aggregation.json",
         "_vh_clean_2.0.010000.segs.json", "_2d-instance-filt.zip", "_2d-label-filt.zip"]

spec = importlib.util.spec_from_file_location("dl", f"{R}/scannet_tools/download-scannet.py")
dl = importlib.util.module_from_spec(spec); spec.loader.exec_module(dl)

def used_gb(root):
    return sum(os.path.getsize(p) for p in glob.glob(root + "/**/*", recursive=True) if os.path.isfile(p)) / 1e9

raw = f"{R}/scannet/raw"
dl.download_label_map(raw)
for split in sys.argv[1:]:
    for sid in [l.strip() for l in open(split) if l.strip()]:
        if used_gb(raw) > MAX_GB:
            sys.exit(f"ABORT: {raw} exceeds {MAX_GB} GB")
        out = f"{raw}/scans/{sid}"
        dl.download_scan(sid, out, TYPES, use_v1_sens=True, skip_existing=True)
        for t in glob.glob(out + "/tmp*"): os.remove(t)  # leftovers of interrupted downloads
print("DONE; total GB", used_gb(raw))
