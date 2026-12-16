# Model card: AI-assisted forensic video triage (UCF-Crime, 14 classes)

## What each model is
- final_heads.pt: dict with keys classes, mu, sd, cfg, seeds, K, heads{"attention": [5 state_dicts], "mean-pool": [5 state_dicts]}, frame_probe.
  The PRIMARY model is the 5-seed ensemble heads["attention"] (attention-pool MIL, 5 epochs, trained on train+val videos).
- clip_feat_stats.pt: {"mu","sd"} computed on TRAIN frames; features are standardised with them before the heads.
- weapon_best.pt / yolo_runs/weapon_clean/weights/best.pt: YOLOv8s, single class "weapon", run at imgsz 960, alert confidence 0.25.
- ckpt/best.pt, ckpt2/best.pt: ResNet-50 baselines (negative results, kept for the comparison table).

## Pipeline
1. Video -> frames at ~3 per second (training used every 10th frame of ~30 fps videos), letterboxed to 64x64 RGB.
2. Per-video content box: pixels with max channel > 12; rows/columns present in > 5% of frames; fall back to full frame if a side < 24 px.
3. Crop to the content box, bilinear resize to 224x224.
4. CLIP ViT-B/16 (openai/clip-vit-base-patch16): vision_model pooler_output -> visual_projection -> 512-d.
   Input normalisation: mean [0.48145466, 0.4578275, 0.40821073], std [0.26862954, 0.26130258, 0.27577711].
5. Standardise with mu/sd, take up to 256 evenly spaced frames per video, run the MIL heads, average the softmax over the 5 seeds.
6. Refer to an analyst when max probability < 0.343 (threshold set on cross-validation predictions).

## Reload the classifier
```python
import torch, torch.nn as nn
fin = torch.load("final_heads.pt", map_location="cpu", weights_only=False)   # only load files you trust
classes, mu, sd = fin["classes"], fin["mu"], fin["sd"]
class MIL(nn.Module):
    def __init__(self, d_in=512, d=256, nc=14):
        super().__init__()
        self.proj = nn.Sequential(nn.Dropout(0.5), nn.Linear(d_in, d), nn.GELU(), nn.Dropout(0.3))
        self.av, self.au, self.aw = nn.Linear(d, 128), nn.Linear(d, 128), nn.Linear(128, 1)
        self.cls = nn.Linear(d, nc)
    def forward(self, x, mask=None):
        if mask is None: mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        h = self.proj(x)
        a = self.aw(torch.tanh(self.av(h)) * torch.sigmoid(self.au(h))).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(a, 1)
        return self.cls((w.unsqueeze(-1) * h).sum(1)), w
heads = []
for s in fin["heads"]["attention"]:
    m = MIL(); m.load_state_dict(s); m.eval(); heads.append(m)
# x: (1, n_frames, 512) standardised CLIP features -> P = torch.stack([torch.softmax(m(x)[0], 1) for m in heads]).mean(0)
```

## Honest performance summary (held-out UCF-Crime test videos, 290 videos, official split)
- 14-way accuracy 62.1% [56.9, 67.2], macro-F1 0.309 [0.248, 0.373]; always-Normal baseline 51.7% / 0.049.
- 13-way crime-type accuracy 37.9% [30.3, 45.8] (chance 7.7%).
- Crime-vs-normal detection AUC 0.958 [0.931, 0.980]; non-semantic baseline 0.787.
- ~70% of videos answered at 78.7% accuracy with referral of the rest (threshold set on cross-validation, not test).
- Weapon detector: mAP@0.5 0.775 (web images), 0.016 (2 held-out CCTV videos, tiny objects).
- Attention weights failed the faithfulness test; logit-margin evidence frames passed.
Labels are video-level and frames are 64x64; some classes have only 2 to 5 test videos.
