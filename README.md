# Transforming Crime Scene Investigations Through the Integration of Artificial Intelligence in Digital Forensics

A Streamlit research prototype for reviewing video evidence. It pairs suggested event categories and selected frames with a record of the file that produced them. A human examiner must assess the original footage and its context. The application cannot establish guilt or determine whether a crime occurred.

**[Live demo](https://manas-ai-digital-forensics.vercel.app/)** · [Direct Streamlit access](https://manas-ai-digital-forensics.streamlit.app/)

Choose a synthetic clip to preview it in your browser while Streamlit starts. Select **Upload to analyzer**, then **Analyze**. The browser sends the selected video to Streamlit. Vercel serves the static page only. If your browser blocks embedded uploads or Streamlit needs to wake up, use the direct link. Do not upload sensitive evidence.

**Cloud checks**

- In a test through the preview page, a two-second synthetic pattern produced three evidence frames and an occlusion map. The SHA-256 in the HTML report matched the original video. YOLO flagged none of six frames. The four-entry ledger verified. A fresh session contained only its own initial entry.
- The classifier suggested Arson (0.35) on an abstract pattern. This false positive illustrates why a person must review every result. The test checks that the app runs and cannot measure model accuracy.
- An earlier direct Streamlit test rejected a one-bit change to a clip under its original filename.

The analyzer runs on Streamlit Community Cloud with Python 3.12 and follows `App/app.py` on `main`. The Vercel deployment uses just `launch/index.html` and `launch/vercel.json`. Redeploy those two files to the same Vercel project when the preview changes. The upload connection accepts only the production origins specified in the two applications.

## Review workflow

An examiner reviewing hours of footage needs to locate relevant moments and demonstrate which file was inspected. Re-encoding a video can change both its hash and its predictions. The application keeps these questions separate.

1. **Check the file.** SHA-256 identifies the uploaded bytes. The first upload establishes a reference within the session. A match confirms byte equality with that reference, without proving how the video was created.
2. **Review the suggestion.** OpenCV samples the video. CLIP encodes the frames and an ensemble scores 14 categories. Low confidence triggers referral for human review. A separate Ultralytics YOLO component flags possible weapons.
3. **Inspect the frames.** Logit margins rank frames by their contribution to the suggested label. An optional occlusion map shows how masking regions changes the score. These visualizations describe model behavior and can be misleading.
4. **Export the review.** The HTML report includes file identity, results and custody events. The application records the report digest in an HMAC-authenticated hash chain.

## Architecture and methodology

| Component | Responsibility |
| --- | --- |
| [Video preview](launch/index.html) | Local preview and upload from the browser to the embedded app |
| [Streamlit application](App/app.py) | Upload, review controls, temporary session storage and report download |
| [Inference module](App/forensic_models.py) | Load models on demand, extract features and score video frames |
| OpenCV, NumPy and Pillow | Decode video, sample frames and prepare images |
| Transformers and PyTorch | CLIP ViT-B/16 frame embeddings and attention-based multiple-instance learning |
| Pandas and Matplotlib | Results tables and visual explanations |
| [Training notebook](App/model/crim-model.ipynb) | Experiments, evaluation and model export |

Training used video-level labels. The classifier standardizes 512-dimensional frame vectors with training statistics, samples up to 256 frames and averages five classifiers' probabilities. The [model card](App/model/trained_models_and_results/MODEL_CARD.md) reports a referral threshold of 0.343 selected by cross-validation.

## Reported evaluation

The model card reports the following results on 290 held-out UCF-Crime videos. Per-video predictions are excluded from this repository, so these figures have not been independently reproduced.

| Measure | Reported result |
| --- | ---: |
| 14-class accuracy | 62.1% |
| Always predict Normal | 51.7% |
| Macro F1 | 0.309 |
| Crime versus normal ROC AUC | 0.958 |
| Crime category accuracy on crime videos | 37.9% |

The binary ranking score does not measure accuracy across all categories. Some categories have only two to five test examples. The detector's reported mAP at IoU 0.5 fell from 0.775 on web images to 0.016 on two CCTV videos. That small sample cannot establish field reliability.

## Local installation

Use Git LFS and a fresh Python 3.12 virtual environment. Start in the repository root. Check the origin of all checkpoints before loading them because deserialization can execute code.

```sh
git lfs install --local
git lfs pull
git lfs fsck
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Then run the following commands.

```sh
python -m pip install -r App/Requirements.txt
python -m streamlit run App/app.py --server.address 127.0.0.1
```

The upload screen and custody ledger open before model initialization. The first analysis needs network access for `openai/clip-vit-base-patch16` unless a local or cached copy is available. The app loads YOLO only when weapon detection is selected. Choose **Upload a video** because the repository excludes test footage. See the [application guide](App/README.md) for offline setup. The CPU test used Python 3.12, PyTorch 2.8.0+cpu and the headless build of OpenCV 4.12.0. The container uses the desktop OpenCV package required by Ultralytics.

## Privacy and limitations

- Each session uses temporary storage for uploads, reports, the signing key and custody records. Download reports before leaving. A fresh session or server restart can lose access to history.
- A modified file with the same name can trigger a mismatch. A renamed, modified file may be registered as new. Keep the original digest independently.
- The ledger and its anchor share a trust boundary. The prototype provides no independent timestamping, authenticated examiner identities or durable evidence archive.
- Use authorized demonstrations only. Public release requires a review of dataset provenance, checkpoint redistribution rights, [Ultralytics licensing](https://www.ultralytics.com/license) and access controls for uploaded and downloadable media.

## Local verification

A two-second synthetic FFmpeg test pattern exercised the upload, CPU inference and HTML download paths. The application sampled seven frames, generated three evidence images and an occlusion map, and recorded zero candidate detections. The downloaded report included the original SHA-256. Changing one bit under the same filename triggered a refusal and a custody event.

**False positive observed.** The classifier suggested Arson with a probability of 0.377 for a generated pattern with no real incident. This exceeds the 0.343 referral threshold. Review every result, including suggestions above the threshold. This test checks execution and supplies no evidence of predictive accuracy.

## Docker

After retrieving Git LFS files, build from the repository root. The image copies application files and checkpoints only. It downloads CLIP on first use. Keep the service private while evaluating it.

```sh
docker build -t forensic-triage .
docker run --rm -p 127.0.0.1:7860:7860 forensic-triage
```

The container listens on port 7860. An untested container build or a successful health check alone does not establish functional readiness.

## License and provenance

The author's original project code is available under the [GNU Affero General Public License, version 3 only](LICENSE). The software comes without warranty. Any network deployment must offer its users the corresponding source for the running version as applicable under the license.

The training notebook references the [UCF Crime Dataset](https://www.kaggle.com/datasets/odins0n/ucf-crime-dataset) and [Weapons in Images](https://www.kaggle.com/datasets/jubaerad/weapons-in-images-segmented-videos). Kaggle lists CC0 for the former and Open Database License with Database Contents License for the latter. The repository excludes those datasets. Check original media rights and [Ultralytics terms](https://www.ultralytics.com/license) before distributing checkpoints or operating a public service. The project license does not grant additional rights over third-party material. CLIP comes from [OpenAI's model repository](https://huggingface.co/openai/clip-vit-base-patch16).
