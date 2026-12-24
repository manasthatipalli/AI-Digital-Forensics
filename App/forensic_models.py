import io

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
ON_GPU = dev.type == "cuda"
DT = torch.float16 if ON_GPU else torch.float32
MAX_FRAMES = 256 if ON_GPU else 160
W_MAX = 48 if ON_GPU else 16
YOLO_DEV = 0 if ON_GPU else "cpu"


def sync():
    if ON_GPU:
        torch.cuda.synchronize()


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


@st.cache_resource(show_spinner="Preparing the classifier and CLIP. The first download is about 600 MB.")
def load_classifier(heads_path, clip_local):
    from transformers import CLIPModel

    fin = torch.load(str(heads_path), map_location="cpu", weights_only=False)
    classes = fin["classes"]
    mu, sd = fin["mu"].to(dev), fin["sd"].to(dev)
    heads = []
    for sdict in fin["heads"]["attention"]:
        m = MIL(nc=len(classes)).to(dev)
        m.load_state_dict(sdict)
        m.eval()
        heads.append(m)
    if (clip_local / "config.json").exists():
        clip = CLIPModel.from_pretrained(str(clip_local), dtype=DT)
    else:
        name = "openai/clip-vit-base-patch16"
        try:
            clip = CLIPModel.from_pretrained(name, dtype=DT, use_safetensors=False, local_files_only=True)
        except OSError:
            clip = CLIPModel.from_pretrained(name, dtype=DT, use_safetensors=False)
    enc = ClipEnc(clip).to(dev).eval()
    return classes, heads, (enc, mu, sd)


@st.cache_resource(show_spinner="Preparing the weapon detector...")
def load_detector(weights_path):
    from ultralytics import YOLO

    return YOLO(str(weights_path))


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
def encode(f64, box, encoder, bs=None):
    enc, mu, sd = encoder
    bs = bs or (128 if ON_GPU else 32)
    bx = torch.as_tensor(box, device=dev).unsqueeze(0)
    out = []
    for i in range(0, len(f64), bs):
        img = torch.as_tensor(f64[i:i + bs], device=dev).permute(0, 3, 1, 2).float().div(255)
        out.append(enc(crop_resize(img, bx.expand(len(img), -1))))
    return (torch.cat(out) - mu) / sd


@torch.no_grad()
def classify(fb, heads):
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


def detect_weapons(small_bgr, yolo, max_frames=W_MAX):
    idx = np.linspace(0, len(small_bgr) - 1, min(len(small_bgr), max_frames)).round().astype(int)
    res = yolo.predict([small_bgr[i] for i in idx], imgsz=960, conf=0.25, verbose=False, device=YOLO_DEV)
    hits = [(float(r.boxes.conf.max()), int(i), r.plot()[..., ::-1]) for i, r in zip(idx, res) if len(r.boxes)]
    hits.sort(key=lambda t: -t[0])
    return len(idx), hits


@torch.no_grad()
def occlusion(frame, box, fb, pos, c, heads, encoder, patch=16, stride=8):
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
    bag[:, pos] = encode(np.stack(variants), box, encoder)
    po = torch.stack([torch.softmax(m(bag)[0], 1) for m in heads]).mean(0)[:, c]
    pb = torch.stack([torch.softmax(m(fb.unsqueeze(0))[0], 1) for m in heads]).mean(0)[0, c]
    hm, ct = np.zeros((64, 64)), np.zeros((64, 64))
    for (r0, c0), dv in zip(coords, (pb - po).cpu().numpy()):
        hm[r0:r0 + patch, c0:c0 + patch] += dv
        ct[r0:r0 + patch, c0:c0 + patch] += 1
    return hm / np.maximum(ct, 1)


def render_heat(frame, box, hm, label):
    x0, x1, y0, y1 = box.astype(int)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
