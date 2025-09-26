# Face Recognition System

A practical computer-vision project that **registers faces** and later **recognizes/flags new images** as either:
1) a known person previously registered in the system, or  
2) an unseen (new) identity.

The system is designed for scenarios like **university cafeteria access**, but the pipeline is generic and works for any small-to-medium face registry.

---

## What this project does

- **Face Registration**: Add one or more images per person to build a gallery of known identities.  
- **Face Recognition / Verification**: Given a new image, determine whether it matches a registered person or is an unseen individual.  
- **Robustness to Real Conditions**: Handles variations in **lighting**, **pose**, **distance**, and **accessories** (e.g., glasses, hats).  
- **Deep Learning Backbone**: Uses a CNN (optionally pretrained) to produce discriminative embeddings for face matching.  
- **Thresholded Decision**: Compares query embeddings to the registry and applies a configurable similarity threshold to accept/reject.  
- **Evaluation**: Reports standard metrics (accuracy, precision, recall, F1; ROC analysis optional).

> All core steps (preprocessing → embedding extraction → gallery matching → decision) are implemented in the notebook for clarity and reproducibility.

---

## Repository Contents

- `ML_vision.ipynb` — End-to-end notebook with:
  - Data loading & preprocessing
  - Model/embedding pipeline (train or load)
  - Registration (gallery building)
  - Inference (query matching)
  - Evaluation & metrics

---

## How it works (Pipeline)

1. **Preprocess**  
   - Detect and align faces (crop/normalize).  
   - Resize to model input size.

2. **Embed**  
   - Pass faces through a CNN (pretrained) to get **face embeddings**.

3. **Register**  
   - For each person, store one or more embeddings in a **gallery** (per-ID vectors).

4. **Match**  
   - For a query image, compute its embedding and compare to gallery (cosine similarity or Euclidean distance).  
   - If max similarity ≥ `THRESHOLD` → return that identity; otherwise → **unseen**.

5. **Evaluate**  
   - Split data into registration / validation sets and compute metrics on held-out images.

---

## Getting Started

### Requirements
- Python 3.9+
- Common CV/ML libs: `numpy`, `opencv-python`, `torch` or `tensorflow` (depending on the chosen backbone), `scikit-learn`, `matplotlib`

> Install the needed packages as prompted in the notebook cells.

### Run
1. Open `ML_vision.ipynb` in **Google Colab**.  
2. Execute cells in order:
   - Setup & imports  
   - Data preparation (point to your images)  
   - Model/embedding setup  
   - Registration (build gallery)  
   - Inference & evaluation
  
  
**Note:** You can register with one or multiple images per person; more images usually improve robustness.
---

## Evaluation & Metrics

- **Accuracy, Precision, Recall, F1**  
- Optional **ROC** curve and **AUC**  
- Report results across challenging conditions (lighting, pose, accessories) to assess robustness.

---

## Notes

- The notebook demonstrates both **registration** and **recognition** flows, so you can quickly adapt it to your own dataset.  
- You can swap the backbone for FaceNet/ArcFace-style embedding models if desired and keep the same matching logic.

