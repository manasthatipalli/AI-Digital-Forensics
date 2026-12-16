AI-ASSISTED FORENSIC VIDEO TRIAGE - STREAMLIT DEMO
===================================================

What this is
------------
A local demo of the trained system from the paper. You give it a video and it:
  1. hashes the file (SHA-256) and checks it against a hash-chained, signed custody ledger,
  2. classifies the video (14 UCF-Crime classes) and says "REFERRED TO ANALYST" when it is not confident,
  3. shows the evidence frames that most support its decision, plus an occlusion map,
  4. runs the weapon detector (YOLOv8),
  5. writes a court-style HTML report and appends everything to the custody ledger.

It is a research prototype. It supports an analyst; it does not decide anything.


1. Folder layout (this is what the app expects)
-----------------------------------------------
App/
  app.py                       <- the Streamlit app
  README.md                    <- this file
  requirements.txt
  model/
    trained_models_and_results/    <- the folder you extracted from trained_models_and_results.zip
      final_heads.pt               (used)
      clip_feat_stats.pt           (used)
      yolo_runs/weapon_clean/weights/best.pt   (used)
      ...everything else in that folder is an archive of results and is NOT needed to run the app
    clip/                      <- OPTIONAL: CLIP weights for offline use (from demo_assets.zip). If absent, CLIP is
                                  downloaded from Hugging Face on the first run (about 600 MB, needs internet once).
  test_clips/                  <- OPTIONAL: demo clips + answer_key.csv (from demo_assets.zip)

The app also finds the demo assets if you extracted demo_assets.zip into App/model/demo_assets/ (then the clips are in
App/model/demo_assets/test_clips/ and CLIP is in App/model/demo_assets/model/clip/). Either layout works.
  data/                        <- created automatically on first run (custody ledger, signing key, reports, uploads)

Your current layout already matches the "model/trained_models_and_results" part.


2. One-time setup (PowerShell or Anaconda Prompt)
-------------------------------------------------
Open a terminal in the App folder, for example:

    cd "E:\Development\AVR\Development Projects\Transforming Crime Scene Investigations Through the Integration of Artificial Intelligence in Digital Forensics\App"

Activate your environment (yours is called rumor):

    conda activate rumor

2a. Install PyTorch first. Pick ONE of these.

    CPU only (works everywhere, slower):
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

    NVIDIA GPU (faster). Check pytorch.org/get-started/locally for the line that matches your driver, for example:
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

    Check that it worked:
        python -c "import torch; print(torch.__version__, 'CUDA available:', torch.cuda.is_available())"

2b. Install the other packages:

        pip install -r requirements.txt

    If you received requirements_kaggle.txt inside demo_assets.zip, you can use it instead. It lists the exact versions
    the models were trained and tested with:

        pip install -r requirements_kaggle.txt

    If a pinned version is not available for your Python or Windows, remove the "==version" part of that line and retry.
    Python 3.10 or newer is recommended (the training notebook used the version written in PYTHON_VERSION.txt).


3. Run
------
From the App folder, with the environment active:

    streamlit run app.py

Your browser opens http://localhost:8501. To stop the app press Ctrl+C in the terminal.

Useful options:
    streamlit run app.py --server.maxUploadSize 1000        (allow uploads up to 1000 MB; the default is 200 MB)
    streamlit run app.py --server.port 8502                 (if port 8501 is busy)
    streamlit run app.py --server.fileWatcherType none      (hides a harmless torch/Streamlit file-watcher warning)

The first start is slow: the models load (and CLIP downloads if model/clip is missing). Later starts are faster.


4. Using the app
----------------
  1. Choose "Bundled test clip" (needs test_clips/) or "Upload a video".
  2. Press Analyze.
  3. Read the result:
       - green box  = model suggestion (confident enough)
       - orange box = REFERRED TO ANALYST (confidence below 0.343), treat the label as a weak hint
       - evidence frames, class probabilities, occlusion map, weapon-detector candidates
       - custody ledger entries added, and a Download button for the HTML report
  4. Demo the custody layer:
       - tick "Simulate tampering" on a bundled clip: one bit of a COPY is flipped and the analysis is refused
         with a hash mismatch recorded in the ledger,
       - press "Verify ledger integrity" in the sidebar at any time.
  5. Untick "Compute occlusion map" and "Run weapon detector" in the sidebar to speed things up on a CPU.

Speed: a few seconds per clip on a GPU; roughly a minute per clip on a CPU with everything ticked.


5. Test clips and offline CLIP (demo_assets.zip from the Kaggle notebook)
-------------------------------------------------------------------------
Unzip demo_assets.zip INTO the App folder so that you get App/test_clips/ and App/model/clip/.
(If you extracted it into App/model/demo_assets/ instead, that also works: the app looks in both places.)
  - test_clips/ has 28 clips (2 per class, chosen at random, not for correctness) and answer_key.csv with the true labels.
  - The clips are 64x64-derived (the training domain) upscaled to 256x256, so they look blurry on purpose.
  - answer_key.csv also lists the classifier's result on the ORIGINAL test frames. In the live app a clip can get a
    different label than in that column. When the same 24 clips were re-encoded and re-analysed, 16 of 24 kept the
    evaluated label. Many of the changes are likely low-confidence cases, which the app refers to an analyst anyway,
    but that has not been verified. Do not present the demo as a re-run of the test accuracy.
  - New clips you add to test_clips/ are registered in the ledger automatically at the next start.

Using your own videos: upload any video. Real CCTV footage (for example from the official UCF-Crime download linked on the
Kaggle dataset page) is a more convincing live illustration, but accuracy on raw footage has NOT been validated.


6. Troubleshooting
------------------
  "Could not find final_heads.pt"        The model folder is in the wrong place. See section 1.
  "A required package is missing"        Install it with pip (section 2), in the same environment you run Streamlit from.
  Very slow first start                  CLIP is downloading (about 600 MB, cached afterwards in your user .cache\huggingface).
  CUDA out of memory                     Close other GPU programs, or force CPU for this terminal:
                                             $env:CUDA_VISIBLE_DEVICES=""      (PowerShell)
                                         then run streamlit again.
  "Cannot open this video file"          The codec is not supported by OpenCV. Convert it, for example:
                                             ffmpeg -i input.avi -c:v libx264 output.mp4
  "Custody ledger FAILED verification"   Files in data/ were edited or deleted by hand. To start fresh, close the app, delete the
                                         data folder, and start again. This erases the custody history, so only do it for a demo.
  Warning mentioning torch.classes       Harmless. Use --server.fileWatcherType none to hide it.
  The page does not update               Press "R" in the browser, or restart the app.


7. Security and honesty notes
-----------------------------
  - data/ledger_key.bin is the ledger signing key. Do not share it or commit it to git. In a real deployment the ledger
    anchor (data/ledger_anchor.json) must be stored OUTSIDE the machine that writes the ledger.
  - The ledger is a signed hash chain, not a blockchain. It detects edits, deletions and forged entries when verified with
    the key and the anchor. It does not make evidence admissible; that is a legal question.
  - Model files are loaded with torch.load(weights_only=False). Only use model files you created yourself.
  - Streamlit listens on localhost only by default. Do not expose it to the internet with sensitive footage.

Validated results (held-out UCF-Crime test videos, 290 videos, official split, evaluated by video):
  - 14-way accuracy 62.1% [56.9, 67.2], macro-F1 0.309 [0.248, 0.373]; always-"Normal" baseline 51.7% / 0.049
  - 13-way crime-type accuracy 37.9% [30.3, 45.8] (chance 7.7%)
  - crime-vs-normal detection AUC 0.958 [0.931, 0.980]; non-semantic baseline 0.787
  - about 70% of videos answered at 78.7% accuracy [73.3, 83.7]; the rest referred to an analyst
  - weapon detector mAP@0.5 0.775 on web images, 0.016 on 42 frames of 2 held-out CCTV videos (tiny objects)
Weak spots: crime-type accuracy is modest, several classes have only 2 to 5 test videos, the weapon detector fails on small
objects in CCTV, and attention weights failed the faithfulness test (so evidence frames use logit-margin scores).