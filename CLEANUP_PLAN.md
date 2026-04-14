# Cleanup & Publishing Plan

Working document for restructuring this archived thesis repository and
publishing it as a portfolio piece on Hugging Face. Written 2026-04-14 as a
handoff to future sessions — pick up from here when you have access to the
other computer.

---

## Goal

Turn this repo from a pile of dated training folders into a **readable archive
+ portfolio piece**. Two deliverables:

1. **GitHub repo** — canonical archive. Navigable by a stranger, honest about
   what is and isn't reproducible.
2. **Hugging Face presence** — model repo + Gradio Space as a demo.

An optional third tier is to *re-engage with the material* (new experiments,
better metrics) before publishing — see [Stretch goal](#stretch-goal-re-engage-with-the-material).

---

## Current blockers

| # | Blocker | Status | Resolution |
|---|---------|--------|------------|
| 1 | Model weights (`*.h5`) not in repo | On "other computer" | Recover this session |
| 2 | Dataset not in repo | Likely same location | Recover — but do **not** publish |
| 3 | TF 2.x / Keras `.h5` version drift risk | Unknown until tested | Verify weights load; export to ONNX on the old machine while its env still works |
| 4 | Class label meanings (0/1/2/3 → anatomy) | In `Obhajoba.pptx` | Extract and record in model card |

**Dataset is medical and came from a hospital/university partner under a
data-use agreement. Do not upload it to Hugging Face, GitHub, or any public
host.** Describe it in the model card (source, counts, class distribution)
without redistributing it.

---

## Do this on the "other computer" (the one with the weights)

Everything here depends on having the old TF environment still working. Don't
upgrade anything on that machine until you've exported what you need.

### 1. Verify weights load
```python
from tensorflow.keras.models import load_model
m = load_model('path/to/20230505_atherosceloris_model.h5')
m.summary()
```
If this fails, you have a TF-version problem and everything below needs
adjustment.

### 2. Run one inference to sanity-check
Load a known input from the dataset, run `m.predict(...)`, confirm the output
shape is `(1, 544, 544, 4)` and the argmax looks like a plausible mask.

### 3. Export to a portable format
`.h5` is fragile across TF versions. Export to both **SavedModel** and **ONNX**:
```python
m.save('atherosclerosis_unet_savedmodel')   # TF-native directory format
# pip install tf2onnx
# python -m tf2onnx.convert --saved-model atherosclerosis_unet_savedmodel --output model.onnx --opset 13
```
ONNX lets the HF Space use `onnxruntime` and avoids pinning TF 2.13-era wheels
that will only get harder to install over time.

### 4. Grab everything else you'll need later

- All 12 `.h5` checkpoints (even if you only publish one, you may want per-run
  metrics for the model card).
- TensorBoard event files from each run (for loss/accuracy curves beyond the
  PNGs already in the repo).
- The dataset itself — for re-evaluation, not for publishing.
- The thesis PDF, if it exists somewhere (linking to it from the model card
  adds credibility).
- The **exact class-to-label mapping** from the thesis or defense slides.

### 5. Re-compute metrics on the test split

The thesis reported Mean IoU ≈ 0.89 on the first run. For the model card you
want more:
- Per-class IoU (the rare class — weight ≈ 14.8 in training — is the
  clinically interesting one and is probably where the model is weakest).
- Per-class Dice.
- Confusion matrix.

Use the same `train_test_split(..., random_state=42, test_size=0.10)` call on
the same input ordering and the numbers should match the thesis. If ordering
has drifted, report whatever you get and say so honestly.

### 6. Copy back to the main machine

Bring to this machine:
- `model.onnx`
- `atherosclerosis_unet_savedmodel/` (directory)
- The original `.h5` (smallest insurance policy)
- A JSON or CSV file with the re-computed metrics
- The class label mapping
- **Not** the dataset — leave it on that machine.

---

## Do this on the main computer (after weights are recovered)

### Phase A — Structural cleanup

Target layout:

```
bachelor-thesis/
├── README.md                  # already written
├── CLEANUP_PLAN.md            # this file — delete when done
├── thesis/
│   ├── Obhajoba.pptx
│   └── (thesis PDF if you have it)
├── src/                       # extracted shared code
│   ├── model.py               # U-Net definition (currently duplicated in every run)
│   ├── train.py               # parameterized training script
│   ├── evaluate.py            # re-compute per-class IoU / Dice / confusion matrix
│   └── testing_dataset.py     # moved from Testing_Dataset_Scripts/
├── runs/
│   ├── README.md              # table: date | goal | result | notes
│   └── 20221030_first_training/   # the 12 folders, unchanged internally
│       └── ...
├── experiments/
│   ├── Comparing.ipynb
│   └── gabor_filter.ipynb
├── evaluation/                # formerly Testing/
│   ├── Confusion_matrix.ipynb
│   ├── only-vein.ipynb
│   └── upside-down-testing.ipynb
├── assets/
│   ├── normal-plaque.png
│   ├── oblique-plaque.png
│   └── model.jpg
└── models_info.xlsx
```

**Principles:**
- **Do not rewrite the 12 run folders internally.** They are a historical
  record. Extract common code into `src/` for new work, but leave the run
  folders frozen.
- Add `runs/README.md` with a table of what each run did, what changed from
  the previous, and the result.
- Delete outright: `Untitled.ipynb` (both locations), `delete_artifacts_script.ipynb`,
  `Testing_Dataset_Scripts/__pycache__/`.

### Phase B — Model repository on Hugging Face

Create `huggingface.co/davidpilny/atherosclerosis-unet` (name TBD). Contents:

- `model.onnx` + `model.h5` + `saved_model/` — all three formats for
  flexibility.
- `inference.py` — minimal loader + predict function using `onnxruntime`.
- `requirements.txt` — pin versions; keep it small (`onnxruntime`, `numpy`,
  `opencv-python`, `pillow`).
- `README.md` (model card) — see template below.
- `examples/` — 2–3 input images + expected masks.

**Model card must include:**
- Intended use + **"Not for clinical use"** disclaimer.
- Dataset description (source, size, class distribution) without the data
  itself.
- Training details (architecture, augmentation, class weights, optimizer).
- Evaluation: per-class IoU, per-class Dice, confusion matrix, split method.
- Limitations: small test set (~54 images at 10% split), no patient-level
  split (leakage risk), single dataset, no external validation.
- Link back to the GitHub repo and thesis defense slides.

### Phase C — Hugging Face Space (Gradio demo)

Create `huggingface.co/spaces/davidpilny/atherosclerosis-unet-demo`. Contents:

- `app.py` — Gradio interface: user uploads a grayscale image → model
  predicts → display original + mask overlay side by side.
- `requirements.txt` — same as model repo.
- References the model repo via `from_pretrained`-style download.

~100 lines of Gradio. This is the piece that actually looks good on a CV or
portfolio page — an interactive demo does more than any README.

---

## Decisions still open

- **Which checkpoint to publish?** Recommendation: final model only. Multiple
  checkpoints without clear distinguishing metrics is noise. Revisit if the
  re-computed metrics show one of the mid-training runs was actually better.
- **Username / repo names on Hugging Face.**
- **License.** Code can be MIT or Apache-2.0. The model weights need more
  thought — if they encode medical data behavior, check with the original
  data provider before picking a permissive license.
- **Thesis PDF — include?** If available and not under embargo, yes.

---

## Stretch goal: re-engage with the material

If the goal isn't just archiving but actually learning from the work with
three more years of experience:

- Implement proper **patient-level split** (the original `random_state=42`
  split likely leaked slices between train and test if the dataset is
  patient-stratified).
- Try **Dice loss or focal loss** instead of weighted cross-entropy for the
  imbalanced classes.
- Add **k-fold cross-validation** for more credible numbers on the small
  dataset.
- Compare to a **modern baseline** (Attention U-Net, DeepLabV3+, or a
  pretrained segmentation model fine-tuned on this data).
- Write a short "what I'd do differently now" section in the model card.

This turns the piece from "student archive" into "matured portfolio work"
and is a much stronger signal on a CV. Budget ~1–2 weeks vs. ~2 days for the
minimum-viable path.

---

## Suggested order of operations

1. Recover weights, dataset, class mapping from the other computer.
2. Export model to ONNX on that machine while the TF env still works.
3. Re-compute metrics (per-class IoU, Dice, confusion matrix).
4. Back on this machine — Phase A structural cleanup.
5. Phase B — publish model repo with honest model card.
6. Phase C — build the Gradio Space on top.
7. (Optional) Stretch-goal re-experiments, then update the model card.

Delete this file once the publication is live and the README links to the HF
repo / Space.
