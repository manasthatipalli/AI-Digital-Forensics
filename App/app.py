import os
import io
import json
import time
import hmac
import hashlib
import base64
import secrets
import threading
import tempfile
import datetime
import html
import random
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AI-assisted forensic video triage", layout="wide")

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import cv2
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from transformers import CLIPModel
    from ultralytics import YOLO
except Exception as ex:
    st.error("A required package is missing or broken: %s\n\nSee README.md, step 2 (install packages)." % ex)
    st.stop()

HERE = Path(__file__).resolve().parent
if "_workspace" not in st.session_state:
    st.session_state["_workspace"] = tempfile.TemporaryDirectory(prefix="triage-")
DATA = Path(st.session_state["_workspace"].name)
for d in (DATA, DATA / "reports", DATA / "uploads", DATA / "_tamper"):
    d.mkdir(parents=True, exist_ok=True)


def find_clips_dir():
    for c in (HERE / "test_clips", HERE / "model" / "demo_assets" / "test_clips"):
        if c.exists() and (list(c.glob("*.mp4")) or list(c.glob("*.avi"))):
            return c
    return HERE / "test_clips"


def find_clip_model_dir():
    for c in (HERE / "model" / "clip", HERE / "model" / "demo_assets" / "model" / "clip"):
        if (c / "config.json").exists():
            return c
    return HERE / "model" / "clip"


CLIPS = find_clips_dir()
CLIP_LOCAL = find_clip_model_dir()


def find_model_root():
    for c in (HERE / "model" / "trained_models_and_results", HERE / "model"):
        if (c / "final_heads.pt").exists():
            return c
    return None


MODEL_ROOT = find_model_root()
if MODEL_ROOT is None:
    st.error("Could not find final_heads.pt. Expected it in  App/model/trained_models_and_results/  (see README.md, 'Folder layout').")
    st.stop()
HEADS_PT = MODEL_ROOT / "final_heads.pt"
STATS_PT = MODEL_ROOT / "clip_feat_stats.pt"
WEAPON_PT = MODEL_ROOT / "yolo_runs" / "weapon_clean" / "weights" / "best.pt"
for p in (HEADS_PT, STATS_PT, WEAPON_PT):
    if not p.exists():
        st.error("Missing model file: %s" % p)
        st.stop()

dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
ON_GPU = dev.type == "cuda"
DT = torch.float16 if ON_GPU else torch.float32
MAX_FRAMES = 256 if ON_GPU else 160
W_MAX = 48 if ON_GPU else 16
YOLO_DEV = 0 if ON_GPU else "cpu"
REFER_THR = 0.343
GENESIS = "0" * 64


def sync():
    if ON_GPU:
        torch.cuda.synchronize()


def canon(d):
    return json.dumps(d, sort_keys=True, separators=(",", ":")).encode()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def verify_ledger(entries, key=None, anchor=None):
    prev, bad = GENESIS, []
    for i, e in enumerate(entries):
        try:
            if e.get("index") != i:
                bad.append((i, "index"))
            if e.get("prev_hash") != prev:
                bad.append((i, "prev_hash"))
            body = {k: v for k, v in e.items() if k not in ("entry_hash", "hmac")}
            if sha256_bytes(canon(body)) != e.get("entry_hash"):
                bad.append((i, "entry_hash"))
            if key is not None:
                exp = hmac.new(key, str(e.get("entry_hash")).encode(), hashlib.sha256).hexdigest()
                if not hmac.compare_digest(exp, str(e.get("hmac", ""))):
                    bad.append((i, "hmac"))
        except Exception:
            bad.append((i, "malformed"))
        prev = e.get("entry_hash") if isinstance(e, dict) else None
    if anchor is not None and (len(entries) != anchor["length"] or prev != anchor["head_hash"]):
        bad.append((len(entries), "anchor"))
    return bad


LED_PATH = DATA / "ledger.jsonl"
KEY_PATH = DATA / "ledger_key.bin"
ANCHOR_PATH = DATA / "ledger_anchor.json"


class LedgerFile:
    def __init__(self, path, key):
        self.path, self.key = path, key
        with open(path, "r", encoding="utf-8") as f:
            self.entries = [json.loads(l) for l in f if l.strip()]

    def append(self, actor, action, evidence_id, evidence_sha256, details=None):
        e = {"index": len(self.entries), "timestamp_utc": now_utc(), "actor": actor, "action": action,
             "evidence_id": evidence_id, "evidence_sha256": evidence_sha256,
             "details": json.loads(json.dumps(details or {}, default=float)),
             "prev_hash": self.entries[-1]["entry_hash"] if self.entries else GENESIS}
        e["entry_hash"] = sha256_bytes(canon(e))
        e["hmac"] = hmac.new(self.key, e["entry_hash"].encode(), hashlib.sha256).hexdigest()
        self.entries.append(e)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(e, sort_keys=True) + "\n")
        return e

    def write_anchor(self):
        with open(ANCHOR_PATH, "w", encoding="utf-8") as f:
            json.dump({"length": len(self.entries), "head_hash": self.entries[-1]["entry_hash"], "created_utc": now_utc()}, f, indent=2)


def clip_files():
    if not CLIPS.exists():
        return []
    return sorted(list(CLIPS.glob("*.mp4")) + list(CLIPS.glob("*.avi")))


@st.cache_resource
def get_lock():
    return threading.Lock()


class MIL(nn.Module):

    def __init__(self, d_in=512, d=256, nc=14):
        super().__init__()
        self.proj = nn.Sequential(nn.Dropout(0.5), nn.Linear(d_in, d), nn.GELU(), nn.Dropout(0.3))
        self.av, self.au, self.aw = nn.Linear(d, 128), nn.Linear(d, 128), nn.Linear(128, 1)
        self.cls = nn.Linear(d, nc)

    def forward(self, x, mask=None):
        if mask is None:
            mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        h = self.proj(x)
        a = self.aw(torch.tanh(self.av(h)) * torch.sigmoid(self.au(h))).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(a, 1)
        return self.cls((w.unsqueeze(-1) * h).sum(1)), w


class ClipEnc(nn.Module):
    def __init__(self, clip):
        super().__init__()
        self.vm, self.proj = clip.vision_model, clip.visual_projection
        self.register_buffer("mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))

    def forward(self, x):
        x = ((x - self.mean) / self.std).to(DT)
        return self.proj(self.vm(pixel_values=x).pooler_output).float()


@st.cache_resource(show_spinner="Loading models (the first run downloads CLIP, about 600 MB, unless model/clip exists)...")
def load_all():
    expected = {
        "best.pt": "d16dd0739388488b814ca9ec92ceb60f68fe771266e7bef4cd3858af9a61fc42",
        "clip_feat_stats.pt": "f9348169160748bea8ed70282259c79c770eb158a0a8ade8d30e16b58b25c7c5",
        "final_heads.pt": "b808da41ff344d00cf094693cd7e2e4304348bd2f61ac6d28c373139272834ab",
    }
    for path in (HEADS_PT, STATS_PT, WEAPON_PT):
        if sha256_file(path) != expected[path.name]:
            raise RuntimeError(f"Invalid model file {path.name}. Verify Git LFS checkout and checkpoint integrity.")
    fin = torch.load(str(HEADS_PT), map_location="cpu", weights_only=False)
    classes = fin["classes"]
    mu, sd = fin["mu"].to(dev), fin["sd"].to(dev)
    heads = []
    for sdict in fin["heads"]["attention"]:
        m = MIL(nc=len(classes)).to(dev)
        m.load_state_dict(sdict)
        m.eval()
        heads.append(m)
    clip_src = str(CLIP_LOCAL) if (CLIP_LOCAL / "config.json").exists() else "openai/clip-vit-base-patch16"
    clip = CLIPModel.from_pretrained(clip_src, dtype=DT, use_safetensors=False if clip_src == "openai/clip-vit-base-patch16" else None)
    enc = ClipEnc(clip).to(dev).eval()
    yolo = YOLO(str(WEAPON_PT))
    prov = {"final_heads.pt": sha256_file(HEADS_PT), "clip_feat_stats.pt": sha256_file(STATS_PT),
            "weapon_best.pt": sha256_file(WEAPON_PT)}
    return {"classes": classes, "mu": mu, "sd": sd, "heads": heads, "enc": enc, "yolo": yolo, "prov": prov}


M = load_all()
classes, mu, sd, heads, enc, yolo, PROV = M["classes"], M["mu"], M["sd"], M["heads"], M["enc"], M["yolo"], M["prov"]
NC = len(classes)
NID = classes.index("NormalVideos")
LOCK = get_lock()


def init_ledger():
    if LED_PATH.exists() and KEY_PATH.exists() and ANCHOR_PATH.exists():
        return
    if any(p.exists() for p in (LED_PATH, KEY_PATH, ANCHOR_PATH)):
        raise RuntimeError("Incomplete custody records. Analysis stopped.")
    KEY_PATH.write_bytes(secrets.token_bytes(32))
    LED_PATH.write_text("")
    led = LedgerFile(LED_PATH, KEY_PATH.read_bytes())
    led.append("lab_system", "SYSTEM_INIT", "-", "-", {"model_provenance": dict(PROV, clip_model_id="openai/clip-vit-base-patch16")})
    led.write_anchor()


def sync_clips():
    led = LedgerFile(LED_PATH, KEY_PATH.read_bytes())
    if verify_ledger(led.entries, led.key, json.loads(ANCHOR_PATH.read_text())):
        return
    known = set(e["evidence_id"] for e in led.entries if e["action"] == "ACQUIRED")
    added = False
    for p in clip_files():
        if p.stem not in known:
            led.append("examiner_A", "ACQUIRED", p.stem, sha256_file(p), {"size_bytes": p.stat().st_size, "source": "bundled demo clip"})
            added = True
    if added:
        led.write_anchor()


with LOCK:
    init_ledger()
    sync_clips()
KEY = KEY_PATH.read_bytes()


def custody_check(led, path):
    h = sha256_file(path)
    stem = Path(path).stem
    acq = [e for e in led.entries if e["action"] == "ACQUIRED"]
    hit = [e for e in acq if e["evidence_sha256"] == h]
    if hit:
        return "VERIFIED", hit[0]["evidence_id"], h
    for entry in acq:
        if entry["details"].get("original_name") == Path(path).name:
            return "MISMATCH", entry["evidence_id"], h
    if any(e["evidence_id"] == stem for e in acq):
        return "MISMATCH", stem, h
    return "NEW", "EV-U-%s" % h[:8], h


def letterbox64(rgb):
    h, w = rgb.shape[:2]
    s = 64.0 / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    im = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((64, 64, 3), np.uint8)
    y0, x0 = (64 - nh) // 2, (64 - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = im
    return out


def sample_video(path, max_frames=MAX_FRAMES):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Cannot open this video file.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if (fps and np.isfinite(fps) and fps > 0) else 30.0
    step = 1 if fps <= 6 else max(1, int(round(fps / 3.0)))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    want = None
    if n_total > 0:
        cand = np.arange(0, n_total, step)
        if len(cand):
            want = set(int(i) for i in cand[np.linspace(0, len(cand) - 1, min(len(cand), max_frames)).round().astype(int)])
    f64, small, times, i = [], [], [], 0
    last = max(want) if want else None
    while True:
        if not cap.grab():
            break
        take = (i in want) if want is not None else (i % step == 0)
        if take:
            ok, bgr = cap.retrieve()
            if ok:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                f64.append(letterbox64(rgb))
                s = 640.0 / max(bgr.shape[:2])
                small.append(cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr)
                times.append(i / fps)
        i += 1
        if last is not None and i > last:
            break
        if want is None and len(f64) >= 600:
            break
    cap.release()
    if len(f64) < 4:
        raise ValueError("Too few readable frames (need at least 4).")
    if len(f64) > max_frames:
        k = np.linspace(0, len(f64) - 1, max_frames).round().astype(int)
        f64, small, times = [f64[j] for j in k], [small[j] for j in k], [times[j] for j in k]
    return np.stack(f64), small, times


def content_box(f64):
    mask = f64.max(-1) > 12
    rf, cf = mask.any(2).mean(0), mask.any(1).mean(0)
    r, c = np.where(rf > 0.05)[0], np.where(cf > 0.05)[0]
    if len(r) < 24 or len(c) < 24:
        return np.array([0, 64, 0, 64], np.float32)
    return np.array([c[0], c[-1] + 1, r[0], r[-1] + 1], np.float32)


def crop_resize(img, box, out=224):
    n = img.size(0)
    sxc, txc = (box[:, 1] - box[:, 0]) / 64.0, (box[:, 0] + box[:, 1]) / 64.0 - 1
    syc, tyc = (box[:, 3] - box[:, 2]) / 64.0, (box[:, 2] + box[:, 3]) / 64.0 - 1
    th = torch.zeros(n, 2, 3, device=dev)
    th[:, 0, 0], th[:, 0, 2], th[:, 1, 1], th[:, 1, 2] = sxc, txc, syc, tyc
    grid = F.affine_grid(th, (n, 3, out, out), align_corners=False)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False).clamp_(0, 1)


@torch.no_grad()
def encode(f64, box, bs=None):
    bs = bs or (128 if ON_GPU else 32)
    bx = torch.as_tensor(box, device=dev).unsqueeze(0)
    out = []
    for i in range(0, len(f64), bs):
        img = torch.as_tensor(f64[i:i + bs], device=dev).permute(0, 3, 1, 2).float().div(255)
        out.append(enc(crop_resize(img, bx.expand(len(img), -1))))
    return (torch.cat(out) - mu) / sd


@torch.no_grad()
def classify(fb):
    xb = fb.unsqueeze(0)
    p = torch.stack([torch.softmax(m(xb)[0], 1) for m in heads]).mean(0)[0]
    pred = int(p.argmax())
    sec = p.clone()
    sec[pred] = -1
    run = int(sec.argmax())
    s = torch.zeros(len(fb), device=dev)
    for m in heads:
        h = m.proj(xb)
        a = m.aw(torch.tanh(m.av(h)) * torch.sigmoid(m.au(h))).squeeze(-1)
        w = torch.softmax(a, 1)
        s += (w * (h * (m.cls.weight[pred] - m.cls.weight[run])).sum(-1))[0] / len(heads)
    return p.cpu().numpy(), pred, s.cpu().numpy()


def detect_weapons(small_bgr, max_frames=W_MAX):
    idx = np.linspace(0, len(small_bgr) - 1, min(len(small_bgr), max_frames)).round().astype(int)
    res = yolo.predict([small_bgr[i] for i in idx], imgsz=960, conf=0.25, verbose=False, device=YOLO_DEV)
    hits = [(float(r.boxes.conf.max()), int(i), r.plot()[..., ::-1]) for i, r in zip(idx, res) if len(r.boxes)]
    hits.sort(key=lambda t: -t[0])
    return len(idx), hits


@torch.no_grad()
def occlusion(frame, box, fb, pos, c, patch=16, stride=8):
    starts = list(range(0, 64 - patch + 1, stride))
    fill = frame.reshape(-1, 3).mean(0).astype(np.uint8)
    variants, coords = [], []
    for r0 in starts:
        for c0 in starts:
            v = frame.copy()
            v[r0:r0 + patch, c0:c0 + patch] = fill
            variants.append(v)
            coords.append((r0, c0))
    bag = fb.unsqueeze(0).expand(len(variants), -1, -1).clone()
    bag[:, pos] = encode(np.stack(variants), box)
    po = torch.stack([torch.softmax(m(bag)[0], 1) for m in heads]).mean(0)[:, c]
    pb = torch.stack([torch.softmax(m(fb.unsqueeze(0))[0], 1) for m in heads]).mean(0)[0, c]
    hm, ct = np.zeros((64, 64)), np.zeros((64, 64))
    for (r0, c0), dv in zip(coords, (pb - po).cpu().numpy()):
        hm[r0:r0 + patch, c0:c0 + patch] += dv
        ct[r0:r0 + patch, c0:c0 + patch] += 1
    return hm / np.maximum(ct, 1)


def render_heat(frame, box, hm, label):
    x0, x1, y0, y1 = box.astype(int)
    fig, ax = plt.subplots(1, 2, figsize=(7, 3.3))
    ax[0].imshow(frame[y0:y1, x0:x1])
    ax[1].imshow(frame[y0:y1, x0:x1])
    ax[1].imshow(hm[y0:y1, x0:x1], cmap="jet", alpha=0.45)
    ax[0].set_title("top evidence frame", fontsize=8)
    ax[1].set_title("occlusion: drop in P(%s)" % label[:12], fontsize=8)
    for a in ax:
        a.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def thumb(frame, box, w=256):
    x0, x1, y0, y1 = box.astype(int)
    c = frame[y0:y1, x0:x1]
    return cv2.resize(c, (w, max(1, int(w * c.shape[0] / c.shape[1]))), interpolation=cv2.INTER_CUBIC)


REPORT_CSS = ("body{font-family:Arial,sans-serif;max-width:980px;margin:24px auto;color:#222}h1{font-size:22px}"
              "h2{font-size:16px;border-bottom:1px solid #ccc;padding-bottom:3px;margin-top:22px}"
              "table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #bbb;padding:3px 8px;text-align:left}"
              ".mono{font-family:monospace;font-size:12px;word-break:break-all}"
              ".warn{background:#fff4e0;padding:8px;border:1px solid #e0b060}")


def b64png(a):
    im = Image.fromarray(a) if isinstance(a, np.ndarray) else a
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def build_report(R, led):
    e = html.escape

    def img(a, w=250):
        return "<img style='width:%dpx;margin:4px' src='data:image/png;base64,%s'>" % (w, b64png(a))

    if R["refer"]:
        head = ("REFERRED TO ANALYST: confidence %.2f is below the review threshold %s. Model's top suggestion: %s (%.2f)."
                % (R["conf"], REFER_THR, R["top3"][0][0], R["top3"][0][1]))
    else:
        head = "Model suggestion: %s (confidence %.2f)." % (R["top3"][0][0], R["conf"])
    cust = ("Evidence hash MATCHES the acquisition record." if R["status"] == "VERIFIED"
            else "No prior custody record exists for this file. The custody chain begins at upload.")
    prov_ok = "yes" if R["prov_ok"] else "NO - model files differ from those recorded at initialisation"
    prov_html = "<br>".join("%s: %s..." % (e(k), v[:24]) for k, v in PROV.items())
    prob_rows = "".join("<tr><td>%s</td><td>%.3f</td></tr>" % (e(c), p) for c, p in R["top3"])
    ev_html = "".join("<figure style='display:inline-block;margin:0'>%s<figcaption style='font-size:12px'>t = %.1f s, score %.3f</figcaption></figure>"
                      % (img(x["img"]), x["t"], x["score"]) for x in R["evidence"])
    heat_html = ("<h2>4. Occlusion map</h2>" + img(R["heat"], 520)) if R["heat"] is not None else ""
    if R["weapon_checked"]:
        weapon_txt = "%d of %d checked frames contained a candidate detection at confidence 0.25." % (R["n_weapon"], R["weapon_checked"])
    else:
        weapon_txt = "The weapon detector was not run for this analysis."
    weapon_imgs = "".join(img(a, 300) for _, _, a in R["weapon_hits"][:3])
    rel = [x for x in led.entries if x["evidence_id"] == R["evidence_id"]][-8:]
    ledger_rows = "".join("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>"
                          % (x["index"], x["timestamp_utc"], e(x["actor"]), e(x["action"])) for x in rel)
    size_txt = "{:,}".format(R["size"])
    head_hash = led.entries[-1]["entry_hash"]
    return f"""<html><head><meta charset='utf-8'><title>Evidence report {e(R['evidence_id'])}</title><style>{REPORT_CSS}</style></head><body>
<h1>Digital Evidence Analysis Report (automated decision support)</h1>
<div class='warn'>Automated output for review by a qualified examiner. It is not a determination of fact or guilt, and the model can be wrong (see Limitations).</div>
<h2>1. Evidence and custody</h2><table>
<tr><th>Evidence ID</th><td>{e(R['evidence_id'])}</td></tr><tr><th>File</th><td>{e(R['file'])} ({size_txt} bytes)</td></tr>
<tr><th>SHA-256</th><td class='mono'>{R['sha256']}</td></tr><tr><th>Custody check</th><td>{cust}</td></tr>
<tr><th>Analysis time (UTC)</th><td>{now_utc()}</td></tr>
<tr><th>Model files match SYSTEM_INIT record</th><td>{prov_ok}</td></tr>
<tr><th>Model file hashes</th><td class='mono'>{prov_html}</td></tr></table>
<h2>2. Finding</h2><p><b>{e(head)}</b></p><p>Crime-vs-normal score (1 - P(Normal)): {R['crime_score']:.2f}. Frames analysed: {R['n_frames']}.</p>
<table><tr><th>Class</th><th>Probability</th></tr>{prob_rows}</table>
<h2>3. Evidence frames (strongest support for the model's label)</h2>
{ev_html}
<p style='font-size:12px'>These frames contributed most to the model's decision. This describes the model's behaviour; it does not show the label is correct.</p>
{heat_html}
<h2>5. Weapon detector (candidate detections only)</h2><p>{weapon_txt}</p>
{weapon_imgs}
<h2>6. Validated performance of this system (held-out UCF-Crime test videos, 290 videos)</h2><table>
<tr><td>14-way accuracy / macro-F1</td><td>62.1% [56.9, 67.2] / 0.309 [0.248, 0.373] (always-Normal baseline: 51.7% / 0.049)</td></tr>
<tr><td>Crime-vs-normal detection AUC</td><td>0.958 [0.931, 0.980]; non-semantic baseline 0.787</td></tr>
<tr><td>At the review threshold</td><td>about 70% of videos answered at 78.7% accuracy [73.3, 83.7]; 72 of 140 crime videos answered</td></tr>
<tr><td>Weapon detector</td><td>mAP@0.5 = 0.775 on web images; 0.016 on 42 frames from 2 held-out CCTV videos (tiny objects)</td></tr></table>
<h2>7. Limitations</h2><ul><li>Training data are 64x64 frames with video-level labels; footage unlike UCF-Crime may behave differently.</li>
<li>Re-encoded or low-quality video can change the prediction (24 re-encoded test clips: 16 matched the evaluated prediction).</li>
<li>Crime-type accuracy is modest, and several classes have few training and test videos.</li>
<li>The weapon detector is unreliable on small objects in CCTV footage; absence of a detection means nothing.</li>
<li>Attention weights were tested and were not faithful explanations; evidence frames use logit-margin scores instead.</li>
<li>The custody ledger is a signed hash chain, not a distributed ledger. Its anchor must be stored outside the ledger.</li></ul>
<h2>8. Custody ledger</h2><table><tr><th>#</th><th>UTC time</th><th>Actor</th><th>Action</th></tr>{ledger_rows}</table>
<p class='mono'>Ledger head hash: {head_hash}<br>A REPORT_GENERATED entry with this report's SHA-256 follows in the ledger.</p></body></html>"""


def analyze(path, explain=True, weapons=True):
    with LOCK:
        timing, t_all = {}, time.perf_counter()
        led = LedgerFile(LED_PATH, KEY)
        with open(ANCHOR_PATH, "r", encoding="utf-8") as f:
            anchor = json.load(f)
        n0 = len(led.entries)
        bad = verify_ledger(led.entries, KEY, anchor)
        if bad:
            return {"status": "LEDGER_FAILURE", "detail": str(bad[:5])}
        init_prov = led.entries[0].get("details", {}).get("model_provenance", {})
        prov_ok = all(init_prov.get(k) == v for k, v in PROV.items())
        t0 = time.perf_counter()
        status, ev_id, h = custody_check(led, path)
        timing["hash + custody check"] = time.perf_counter() - t0
        R = {"status": status, "evidence_id": ev_id, "sha256": h, "file": os.path.basename(path),
             "size": os.path.getsize(path), "prov_ok": prov_ok}
        if status == "MISMATCH":
            R["expected_sha256"] = [x["evidence_sha256"] for x in led.entries if x["action"] == "ACQUIRED" and x["evidence_id"] == ev_id][0]
            led.append("lab_system", "HASH_MISMATCH", ev_id, h, {"expected_sha256": R["expected_sha256"], "action_taken": "analysis refused"})
            led.write_anchor()
            R["new_entries"] = [(x["index"], x["action"]) for x in led.entries[n0:]]
            R["head"] = led.entries[-1]["entry_hash"]
            return R
        if status == "NEW":
            led.append("demo_user", "ACQUIRED", ev_id, h, {"source": "uploaded via demo", "size_bytes": R["size"], "original_name": R["file"]})
        else:
            led.append("lab_system", "HASH_VERIFIED", ev_id, h, {"result": "match"})
        led.write_anchor()
        t0 = time.perf_counter()
        f64, small, times = sample_video(path)
        timing["decode + sample"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        box = content_box(f64)
        fb = encode(f64, box)
        sync()
        timing["CLIP features"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        p, pred, s = classify(fb)
        sync()
        timing["classifier"] = time.perf_counter() - t0
        n_chk, hits = 0, []
        if weapons:
            t0 = time.perf_counter()
            n_chk, hits = detect_weapons(small)
            timing["weapon detector"] = time.perf_counter() - t0
        heat = None
        if explain:
            t0 = time.perf_counter()
            top = int(np.argmax(s))
            heat = render_heat(f64[top], box, occlusion(f64[top], box, fb, top, pred), classes[pred])
            timing["occlusion map"] = time.perf_counter() - t0
        order = np.argsort(-s)[:3]
        R.update(n_frames=len(f64), P=p, pred=pred, conf=float(p.max()), refer=bool(p.max() < REFER_THR),
                 crime_score=float(1 - p[NID]), top3=[(classes[i], float(p[i])) for i in np.argsort(-p)[:3]],
                 evidence=[{"pos": int(q), "t": float(times[q]), "score": float(s[q]), "img": thumb(f64[q], box)} for q in order],
                 weapon_checked=n_chk, n_weapon=len(hits), weapon_hits=hits, heat=heat, S=s, times=times)
        t0 = time.perf_counter()
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        jp = DATA / "reports" / ("%s_%s.json" % (ev_id, ts))
        with open(jp, "w", encoding="utf-8") as f:
            json.dump({"evidence_id": ev_id, "sha256": h, "pred": classes[pred], "confidence": R["conf"], "referred": R["refer"],
                       "crime_score": R["crime_score"], "top3": R["top3"], "frames": R["n_frames"],
                       "weapon_frames": R["n_weapon"], "model_files_match": prov_ok}, f, indent=2)
        led.append("lab_system", "ANALYSIS_COMPLETED", ev_id, h,
                   {"prediction": classes[pred], "confidence": round(R["conf"], 4), "referred": R["refer"],
                    "crime_score": round(R["crime_score"], 4), "weapon_frames": R["n_weapon"],
                    "model_files_match": prov_ok, "results_sha256": sha256_file(jp)})
        rp = DATA / "reports" / ("%s_%s.html" % (ev_id, ts))
        rp.write_text(build_report(R, led), encoding="utf-8")
        led.append("lab_system", "REPORT_GENERATED", ev_id, h, {"report_file": rp.name, "report_sha256": sha256_file(rp)})
        led.write_anchor()
        R["report_path"] = str(rp)
        timing["ledger + report"] = time.perf_counter() - t0
        timing["TOTAL"] = time.perf_counter() - t_all
        R["timing"] = timing
        R["new_entries"] = [(x["index"], x["action"]) for x in led.entries[n0:]]
        R["head"] = led.entries[-1]["entry_hash"]
        return R


def private_image(target, image, width, caption=None):
    target.markdown(f'<img src="data:image/png;base64,{b64png(image)}" width="{width}" style="max-width:100%" alt="Analysis image">', unsafe_allow_html=True)
    if caption:
        target.caption(caption)


def show_result(R):
    st_ = R["status"]
    if st_ == "LEDGER_FAILURE":
        st.error("Custody ledger FAILED verification. No analysis was run.\n\nDetails: %s" % R["detail"])
        return
    if st_ == "MISMATCH":
        st.error("Analysis refused: the evidence hash does not match the acquisition record for %s." % R["evidence_id"])
        st.code("expected  %s\nobserved  %s" % (R["expected_sha256"], R["sha256"]))
        st.write("The event was written to the custody ledger: %s" % R["new_entries"])
        return
    t1 = R["top3"][0]
    if R["refer"]:
        st.warning("REFERRED TO ANALYST - confidence %.2f is below the review threshold (%s). Top suggestion: %s (%.2f)."
                   % (R["conf"], REFER_THR, t1[0], t1[1]))
    else:
        st.success("Model suggestion: %s (confidence %.2f)" % (t1[0], R["conf"]))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Crime-vs-normal score", "%.2f" % R["crime_score"])
    c2.metric("Frames analysed", R["n_frames"])
    c3.metric("Custody", "Verified" if R["status"] == "VERIFIED" else "New evidence")
    c4.metric("Processing time", "%.1f s" % R["timing"]["TOTAL"])
    st.caption("Evidence ID %s | models match initialisation record: %s | device: %s"
               % (R["evidence_id"], "yes" if R["prov_ok"] else "NO", dev.type.upper()))

    st.subheader("Class probabilities (top 5)")
    order = np.argsort(-R["P"])[:5]
    st.bar_chart(pd.DataFrame({"probability": [float(R["P"][i]) for i in order]}, index=[classes[i] for i in order]))

    st.subheader("Evidence frames (strongest support for the model's label)")
    cols = st.columns(3)
    for col, x in zip(cols, R["evidence"]):
        private_image(col, x["img"], caption="t = %.1f s | evidence score %.3f" % (x["t"], x["score"]), width=260)
    st.caption("These are the frames that contributed most to the model's decision. They describe the model's behaviour; "
               "they do not show that the label is correct.")
    with st.expander("Per-frame evidence score over time"):
        st.line_chart(pd.DataFrame({"evidence score": R["S"]}, index=pd.Index(R["times"], name="seconds")))

    if R["heat"] is not None:
        st.subheader("Occlusion map (top evidence frame)")
        private_image(st, R["heat"], width=620)

    st.subheader("Weapon detector (candidate detections only)")
    if R["weapon_checked"]:
        st.write("%d of %d checked frames contain a candidate detection at confidence 0.25. The detector is unreliable on "
                 "small objects in CCTV footage, so no detection does not mean no weapon." % (R["n_weapon"], R["weapon_checked"]))
        wcols = st.columns(4)
        for col, (c, i, a) in zip(wcols, R["weapon_hits"][:4]):
            private_image(col, a, caption="frame %d | conf %.2f" % (i, c), width=240)
    else:
        st.write("Not run.")

    st.subheader("Custody ledger")
    st.write("Entries added by this analysis: %s" % R["new_entries"])
    st.code("Ledger head hash: %s" % R["head"])
    with open(R["report_path"], "rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")
        filename = html.escape(os.path.basename(R["report_path"]), quote=True)
        st.markdown(f'<a download="{filename}" href="data:text/html;base64,{encoded}" style="display:inline-block;padding:.35rem .75rem;border:1px solid currentColor;border-radius:.5rem;text-decoration:none;color:inherit">Download report (HTML)</a>', unsafe_allow_html=True)
    with st.expander("Timing by stage"):
        st.table(pd.DataFrame({"seconds": [round(v, 3) for v in R["timing"].values()]}, index=list(R["timing"].keys())))


with st.sidebar:
    st.header("Settings")
    explain = st.checkbox("Compute occlusion map", True)
    weapons = st.checkbox("Run weapon detector", True)
    st.caption("Device: %s | review threshold: %s" % (dev.type.upper(), REFER_THR))
    st.caption("Clips folder: %s" % CLIPS.relative_to(HERE) if CLIPS.exists() else "Clips folder: not found")
    st.caption("CLIP weights: %s" % ("local copy" if (CLIP_LOCAL / "config.json").exists() else "downloaded from Hugging Face"))
    st.divider()
    st.header("Custody ledger")
    if st.button("Verify ledger integrity"):
        led_v = LedgerFile(LED_PATH, KEY)
        with open(ANCHOR_PATH, "r", encoding="utf-8") as f:
            bad_v = verify_ledger(led_v.entries, KEY, json.load(f))
        if bad_v:
            st.error("INTEGRITY FAILURE: %s" % (bad_v[:5],))
        else:
            st.success("Ledger OK: %d entries, anchor matches." % len(led_v.entries))
    with st.expander("Last ledger entries"):
        led_v = LedgerFile(LED_PATH, KEY)
        st.dataframe(pd.DataFrame([{"#": x["index"], "time (UTC)": x["timestamp_utc"], "actor": x["actor"], "action": x["action"],
                                    "evidence": x["evidence_id"]} for x in led_v.entries[-15:]]))

st.title("AI-assisted forensic video triage")
st.caption("[Source code](https://github.com/manasthatipalli/AI-Digital-Forensics) · AGPL-3.0 · Use synthetic or authorized footage only.")
st.caption("Research prototype - decision support only. It is not a determination of fact or guilt.")

left, right = st.columns([1, 2])
with left:
    st.subheader("1. Choose a video")
    st.caption("Uploads, reports and custody history are temporary and limited to this session. Download reports before leaving.")
    mode = st.radio("Video source", ["Bundled test clip", "Upload a video"], horizontal=True)
    path, tamper, upload = None, False, None
    clips = clip_files()
    if mode == "Bundled test clip":
        if clips:
            choice = st.selectbox("Test clip", [p.stem for p in clips])
            path = str(dict((p.stem, p) for p in clips)[choice])
            tamper = st.checkbox("Simulate tampering (flip 1 bit in a copy of this clip)", False)
        else:
            st.info("No clips found. Looked in test_clips/ and model/demo_assets/test_clips/ (see README.md), or switch to 'Upload a video'.")
    else:
        upload = st.file_uploader("Upload a video file", type=["mp4", "avi", "mov", "mkv", "m4v"])
        if upload is not None:
            try:
                encoded = base64.b64encode(upload.getbuffer()).decode("ascii")
                st.markdown(f'<video controls style="width:100%" src="data:video/mp4;base64,{encoded}"></video>', unsafe_allow_html=True)
            except Exception:
                pass
    go = st.button("Analyze", type="primary")

    if go:
        st.session_state.pop("R", None)
        run_path = None
        if mode == "Bundled test clip":
            if path is None:
                st.warning("No clip selected.")
            elif tamper:
                dst = DATA / "_tamper" / os.path.basename(path)
                data = bytearray(open(path, "rb").read())
                data[random.randrange(len(data))] ^= 1 << random.randrange(8)
                dst.write_bytes(bytes(data))
                run_path = str(dst)
            else:
                run_path = path
        else:
            if upload is None:
                st.warning("Please upload a video first.")
            else:
                dst = Path(tempfile.mkdtemp(dir=DATA / "uploads")) / Path(upload.name).name
                dst.write_bytes(upload.getbuffer())
                run_path = str(dst)
        if run_path:
            try:
                with st.spinner("Analyzing (hash check, features, classifier, weapon detector)..."):
                    st.session_state["R"] = analyze(run_path, explain=explain, weapons=weapons)
            except Exception as ex:
                st.session_state["R"] = None
                st.error("Analysis failed. Check the video format and try again.")
            finally:
                if mode == "Upload a video":
                    dst.unlink(missing_ok=True)
                    dst.parent.rmdir()

with right:
    st.subheader("2. Result")
    R_ = st.session_state.get("R")
    if R_ is None:
        st.info("Pick a video and press Analyze.")
    else:
        show_result(R_)

with st.expander("About this prototype: validated performance and limitations"):
    st.markdown(
        "**Held-out UCF-Crime test videos (290 videos, official split, by-video evaluation)**\n\n"
        "| Measure | Result |\n|---|---|\n"
        "| 14-way accuracy / macro-F1 | 62.1% [56.9, 67.2] / 0.309 [0.248, 0.373] (always-Normal baseline: 51.7% / 0.049) |\n"
        "| 13-way crime-type accuracy | 37.9% [30.3, 45.8] (chance 7.7%) |\n"
        "| Crime-vs-normal detection AUC | 0.958 [0.931, 0.980] (non-semantic baseline 0.787) |\n"
        "| At the review threshold | about 70% of videos answered at 78.7% accuracy [73.3, 83.7]; the rest referred |\n"
        "| Weapon detector | mAP@0.5 0.775 on web images; 0.016 on 42 frames from 2 held-out CCTV videos |\n\n"
        "**Limitations**\n\n"
        "- Trained on 64x64 frames with video-level labels; footage unlike UCF-Crime may behave differently.\n"
        "- Re-encoded or low-quality video can change the prediction (24 re-encoded test clips: 16 matched the evaluated prediction).\n"
        "- Crime-type accuracy is modest; several classes have only 2 to 5 test videos.\n"
        "- The weapon detector fails on tiny objects in CCTV footage.\n"
        "- Attention weights were not faithful explanations; evidence frames use logit-margin scores.\n"
        "- The custody ledger is a signed hash chain, not a distributed ledger; its anchor must be stored outside the ledger.\n")