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

import streamlit as st

st.set_page_config(page_title="AI-assisted forensic video triage", layout="wide")

HERE = Path(__file__).resolve().parent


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


REFER_THR = 0.343
GENESIS = "0" * 64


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


@st.cache_resource(show_spinner=False)
def get_lock():
    return threading.Lock()


@st.cache_data(show_spinner=False)
def check_models(signatures):
    expected = {
        "best.pt": "d16dd0739388488b814ca9ec92ceb60f68fe771266e7bef4cd3858af9a61fc42",
        "clip_feat_stats.pt": "f9348169160748bea8ed70282259c79c770eb158a0a8ade8d30e16b58b25c7c5",
        "final_heads.pt": "b808da41ff344d00cf094693cd7e2e4304348bd2f61ac6d28c373139272834ab",
    }
    for filename, _, _ in signatures:
        path = Path(filename)
        if sha256_file(path) != expected[path.name]:
            raise RuntimeError(f"Invalid model file {path.name}. Verify Git LFS checkout and checkpoint integrity.")
    return {"final_heads.pt": expected["final_heads.pt"], "clip_feat_stats.pt": expected["clip_feat_stats.pt"],
            "weapon_best.pt": expected["best.pt"]}


def model_provenance():
    signatures = []
    for path in (HEADS_PT, STATS_PT, WEAPON_PT):
        info = path.stat()
        signatures.append((str(path), info.st_size, (info.st_mtime_ns, info.st_ctime_ns)))
    return check_models(signatures)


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


REPORT_CSS = ("body{font-family:Arial,sans-serif;max-width:980px;margin:24px auto;color:#222}h1{font-size:22px}"
              "h2{font-size:16px;border-bottom:1px solid #ccc;padding-bottom:3px;margin-top:22px}"
              "table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #bbb;padding:3px 8px;text-align:left}"
              ".mono{font-family:monospace;font-size:12px;word-break:break-all}"
              ".warn{background:#fff4e0;padding:8px;border:1px solid #e0b060}")


def b64png(a):
    import numpy as np
    from PIL import Image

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


class ModelLoadError(RuntimeError):
    pass


def analyze(path, explain=True, weapons=True):
    with LEDGER_LOCK:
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
        with st.spinner("Analyzing video...", show_time=True), LOCK:
            timing["queue"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            try:
                import numpy as np
                import forensic_models as models
            except ImportError as ex:
                raise ModelLoadError from ex
            timing["analysis libraries"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            f64, small, times = models.sample_video(path)
            timing["decode + sample"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            try:
                if model_provenance() != PROV:
                    raise RuntimeError("Model files changed.")
                classes, heads, encoder = models.load_classifier(HEADS_PT, CLIP_LOCAL)
                if weapons:
                    yolo = models.load_detector(WEAPON_PT)
            except Exception as ex:
                raise ModelLoadError from ex
            timing["model setup"] = time.perf_counter() - t0
            R.update(classes=list(classes), device=models.dev.type.upper())
            t0 = time.perf_counter()
            box = models.content_box(f64)
            fb = models.encode(f64, box, encoder)
            models.sync()
            timing["CLIP features"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            p, pred, s = models.classify(fb, heads)
            models.sync()
            timing["classifier"] = time.perf_counter() - t0
            n_chk, hits = 0, []
            if weapons:
                t0 = time.perf_counter()
                n_chk, hits = models.detect_weapons(small, yolo)
                timing["weapon detector"] = time.perf_counter() - t0
            heat = None
            if explain:
                t0 = time.perf_counter()
                top = int(np.argmax(s))
                heatmap = models.occlusion(f64[top], box, fb, top, pred, heads, encoder)
                heat = models.render_heat(f64[top], box, heatmap, classes[pred])
                timing["occlusion map"] = time.perf_counter() - t0
        order = np.argsort(-s)[:3]
        R.update(n_frames=len(f64), P=p, pred=pred, conf=float(p.max()), refer=bool(p.max() < REFER_THR),
                 crime_score=float(1 - p[classes.index("NormalVideos")]), top3=[(classes[i], float(p[i])) for i in np.argsort(-p)[:3]],
                 evidence=[{"pos": int(q), "t": float(times[q]), "score": float(s[q]), "img": models.thumb(f64[q], box)} for q in order],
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
    import numpy as np
    import pandas as pd

    classes = R["classes"]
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
               % (R["evidence_id"], "yes" if R["prov_ok"] else "NO", R["device"]))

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


def video_preview(upload):
    current = {"id": None}
    if upload is not None:
        current = {"id": upload.file_id, "name": upload.name, "size": upload.size}
    st.components.v2.component("local_video_preview", js=r"""
export default function({parentElement, data}) {
    const root = parentElement
    root.disposePreview?.()
    function capture(event) {
        if (!event.target.closest?.('[data-testid="stFileUploaderDropzone"]')) return
        const files = event.dataTransfer?.files || event.target.files
        const file = files?.[0]
        if (files?.length !== 1 || !file?.size || file.size > 200 * 1024 * 1024 ||
            !/\.(mp4|avi|mov|mkv|m4v)$/i.test(file.name)) return
        root.pending = file
    }
    document.addEventListener("change", capture, true)
    document.addEventListener("drop", capture, true)
    if ((root.selection?.id ?? null) !== data.id) {
        const file = root.pending
        root.pending = null
        root.selection = data.id && file && data.size === file.size && data.name === file.name
            ? {id: data.id, file} : null
    }
    let url
    if (data.id && root.selection) {
        const video = document.createElement("video")
        url = URL.createObjectURL(root.selection.file)
        video.src = url
        video.controls = true
        video.playsInline = true
        video.preload = "metadata"
        video.style.width = "100%"
        root.appendChild(video)
        video.onerror = () => {
            video.replaceWith("This browser can’t preview this video. You can still analyze it.")
        }
    } else if (data.id) {
        root.append("Preview unavailable. You can still analyze this video.")
    }
    const dispose = () => {
        document.removeEventListener("change", capture, true)
        document.removeEventListener("drop", capture, true)
        if (url) URL.revokeObjectURL(url)
        root.replaceChildren()
        delete root.disposePreview
    }
    root.disposePreview = dispose
    return () => { if (root.disposePreview === dispose) dispose() }
}
""")(key="local_video_preview", data=current)


def clear_analysis():
    st.session_state.pop("R", None)


def enable_launch_upload():
    st.components.v2.component("launch_upload", js=r"""
export default function() {
    if (window.top === window || !window.MessageChannel || !window.DataTransfer) return
    const channel = new MessageChannel()
    const destination = "https://manas-ai-digital-forensics.vercel.app"
    let timer
    function connect() {
        const input = document.querySelector('input[type="file"]')
        if (!input || input.disabled) {
            timer = setTimeout(connect, 150)
            return
        }
        channel.port1.onmessage = ({data}) => {
            channel.port1.onmessage = null
            try {
                if (!(data instanceof File) || !data.size || data.size > 200 * 1024 * 1024 ||
                    !/\.(mp4|avi|mov|mkv|m4v)$/i.test(data.name) || !input.isConnected || input.disabled) {
                    channel.port1.postMessage("rejected")
                    return
                }
                const batch = new DataTransfer()
                batch.items.add(data)
                input.files = batch.files
                input.dispatchEvent(new Event("change", {bubbles: true}))
                channel.port1.postMessage("accepted")
            } catch {
                channel.port1.postMessage("rejected")
            }
        }
        window.top.postMessage("forensic-uploader-ready", destination, [channel.port2])
    }
    connect()
    return () => {
        clearTimeout(timer)
        channel.port1.close()
    }
}
""")(key="launch_upload")


def display_ledger():
    if verify_requested:
        led_v = LedgerFile(LED_PATH, KEY)
        with open(ANCHOR_PATH, "r", encoding="utf-8") as f:
            bad_v = verify_ledger(led_v.entries, KEY, json.load(f))
        if bad_v:
            st.error("INTEGRITY FAILURE: %s" % (bad_v[:5],))
        else:
            st.success("Ledger OK: %d entries, anchor matches." % len(led_v.entries))
    with st.expander("Last ledger entries"):
        led_v = LedgerFile(LED_PATH, KEY)
        if len(led_v.entries) == 1 and led_v.entries[0]["action"] == "SYSTEM_INIT":
            first = led_v.entries[0]
            st.caption(f"#{first['index']} · {first['timestamp_utc']} UTC · {first['actor']} · SYSTEM_INIT · {first['evidence_id']}")
            return
        import pandas as pd
        st.dataframe(pd.DataFrame([{"#": x["index"], "time (UTC)": x["timestamp_utc"], "actor": x["actor"], "action": x["action"],
                                    "evidence": x["evidence_id"]} for x in led_v.entries[-15:]]))


st.title("AI-assisted forensic video triage")
st.caption("[Source code](https://github.com/manasthatipalli/AI-Digital-Forensics) · AGPL-3.0 · Use synthetic or authorized footage only.")
st.caption("Research prototype - decision support only. It is not a determination of fact or guilt.")

left, right = st.columns([1, 2])
with left:
    st.subheader("1. Choose a video")
    st.caption("Uploads, reports and custody history are temporary and limited to this session. Download reports before leaving.")
    clips = clip_files()
    mode = "Upload a video"
    if clips:
        mode = st.radio("Video source", ["Bundled test clip", "Upload a video"], horizontal=True)
    path, tamper, upload = None, False, None
    if mode == "Bundled test clip":
        choice = st.selectbox("Test clip", [p.stem for p in clips])
        path = str(dict((p.stem, p) for p in clips)[choice])
        tamper = st.checkbox("Simulate tampering (flip 1 bit in a copy of this clip)", False)
    else:
        upload = st.file_uploader("Upload a video file", type=["mp4", "avi", "mov", "mkv", "m4v"], on_change=clear_analysis)
        video_preview(upload)
        if upload is None and st.query_params.get("launch") == "1":
            enable_launch_upload()
            st.caption("[Trouble uploading? Open Streamlit directly](https://manas-ai-digital-forensics.streamlit.app/)")
    go = st.button("Analyze", type="primary")

with st.sidebar:
    st.header("Settings")
    explain = st.checkbox("Compute occlusion map", True)
    weapons = st.checkbox("Run weapon detector", True)
    device = (st.session_state.get("R") or {}).get("device")
    st.caption(("Device: %s | " % device if device else "") + "Review threshold: %s" % REFER_THR)
    st.caption("CLIP weights: %s" % ("local copy" if (CLIP_LOCAL / "config.json").exists() else "Loaded on first analysis from cache or Hugging Face."))
    st.divider()
    st.header("Custody ledger")
    verify_requested = st.button("Verify ledger integrity")
    history = st.empty()

if "_workspace" not in st.session_state:
    st.session_state["_workspace"] = tempfile.TemporaryDirectory(prefix="triage-")
DATA = Path(st.session_state["_workspace"].name)
for d in (DATA, DATA / "reports", DATA / "uploads", DATA / "_tamper"):
    d.mkdir(parents=True, exist_ok=True)
LED_PATH = DATA / "ledger.jsonl"
KEY_PATH = DATA / "ledger_key.bin"
ANCHOR_PATH = DATA / "ledger_anchor.json"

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

PROV = model_provenance()
LOCK = get_lock()
if "_ledger_lock" not in st.session_state:
    st.session_state["_ledger_lock"] = threading.RLock()
LEDGER_LOCK = st.session_state["_ledger_lock"]
with LEDGER_LOCK:
    init_ledger()
    if CLIPS.exists():
        sync_clips()
KEY = KEY_PATH.read_bytes()

with left:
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
                st.session_state["R"] = analyze(run_path, explain=explain, weapons=weapons)
            except ModelLoadError:
                st.session_state["R"] = None
                st.error("The AI models could not load. Retry Analyze in a moment. The first run needs access to Hugging Face.")
            except Exception:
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


with history.container(), LEDGER_LOCK:
    display_ledger()
