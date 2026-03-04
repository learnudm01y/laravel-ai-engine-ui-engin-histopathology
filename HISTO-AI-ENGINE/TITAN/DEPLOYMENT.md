# TITAN Clinical AI — Deployment Guide
## GitHub → Google Cloud

---

## 1. What Goes to GitHub (Code Only)

```
LaravelHistoGUI/
├── app/                    ← Laravel PHP code
├── resources/              ← Blade views / CSS / JS
├── routes/                 ← API & web routes
├── HISTO-AI-ENGINE/
│   └── TITAN/
│       ├── web_api/        ← FastAPI server code
│       ├── titan/          ← Core Python package
│       ├── CLAM/           ← Patch extraction code
│       ├── titan_config.py
│       ├── requirements_cloud.txt   ← ALL server dependencies
│       ├── download_weights.py      ← Weight download script
│       ├── cloud_setup.sh           ← One-command server setup
│       └── ...
└── .gitignore
```

**What is EXCLUDED (never committed):**
- `weights/` — TITAN + SAM model weights
- `model_weights/` — CONCH weights
- `*.pth / *.bin / *.safetensors / *.pkl` — any weight file
- `*.svs / *.ndpi / *.tiff` — whole slide images
- `TITAN_CORE_OUTPUT/` — extracted feature cache
- `photos for test/` — local test slides
- `venv/`, `__pycache__/`, `dist/`, `build_work/`

---

## 2. First-Time GitHub Setup

```bash
# Inside LaravelHistoGUI/
git init
git remote add origin https://github.com/<your-org>/histo-titan.git

git add .
git status          # verify no *.pth / *.bin files appear

git commit -m "feat: initial TITAN Clinical AI project"
git push -u origin main
```

---

## 3. Model Weights → Google Cloud Storage (One-Time Upload)

Do this **once** from your local machine that has the weights:

```bash
# Authenticate with GCS
gcloud auth login
gcloud config set project YOUR_GCP_PROJECT_ID

# Create a bucket
gsutil mb -l us-central1 gs://histo-titan-weights

# Upload weights from your local machine
gsutil -m cp -r \
    HISTO-AI-ENGINE/TITAN/weights \
    HISTO-AI-ENGINE/TITAN/model_weights \
    gs://histo-titan-weights/

# Verify
gsutil ls -r gs://histo-titan-weights/
```

---

## 4. Deploy to Google Cloud Compute Engine

### 4a. Create the VM
```bash
gcloud compute instances create titan-server \
    --zone=us-central1-a \
    --machine-type=n1-standard-8 \
    --image-family=ubuntu-2204-lts \
    --image-project=ubuntu-os-cloud \
    --boot-disk-size=100GB \
    --scopes=storage-read-only
```

> For GPU support, add:
> `--accelerator=type=nvidia-tesla-t4,count=1 --maintenance-policy=TERMINATE`

### 4b. SSH into the VM and run setup
```bash
gcloud compute ssh titan-server --zone=us-central1-a

# On the VM:
git clone https://github.com/<your-org>/histo-titan.git
cd histo-titan/HISTO-AI-ENGINE/TITAN

# Set environment variables
export GCS_BUCKET="gs://histo-titan-weights"
export HF_TOKEN="hf_xxxxxxxxxxxx"   # only if using gated models
export PORT=8080

# One-command setup (installs deps + downloads weights + starts server)
chmod +x cloud_setup.sh
./cloud_setup.sh
```

---

## 5. Deploy to Google Cloud Run (Containerized)

### 5a. Dockerfile
Create `HISTO-AI-ENGINE/TITAN/Dockerfile`:
```dockerfile
FROM python:3.11-slim

RUN apt-get update && apt-get install -y \
    openslide-tools libopenslide-dev \
    libgl1-mesa-glx libglib2.0-0 \
    wget curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

RUN pip install --no-cache-dir -r requirements_cloud.txt
RUN pip install -e .

ENV PORT=8080
ENV GCS_BUCKET=""
ENV HF_TOKEN=""

# Download weights at container startup
CMD python download_weights.py --from-gcs --bucket "$GCS_BUCKET" && \
    uvicorn web_api.main:app --host 0.0.0.0 --port $PORT --workers 1
```

### 5b. Build & Deploy
```bash
cd HISTO-AI-ENGINE/TITAN

gcloud builds submit --tag gcr.io/YOUR_PROJECT/titan-api .

gcloud run deploy titan-api \
    --image gcr.io/YOUR_PROJECT/titan-api \
    --platform managed \
    --region us-central1 \
    --memory 16Gi \
    --cpu 4 \
    --timeout 3600 \
    --set-env-vars GCS_BUCKET=gs://histo-titan-weights \
    --allow-unauthenticated
```

---

## 6. Required Libraries Summary

Install everything with one command:
```bash
pip install -r requirements_cloud.txt
```

| Category | Key Packages |
|---|---|
| Web API | `fastapi`, `uvicorn`, `gunicorn`, `python-multipart` |
| Deep Learning | `torch>=2.2`, `torchvision`, `timm`, `einops` |
| HuggingFace | `transformers>=4.40`, `huggingface_hub>=0.23`, `safetensors` |
| Vision / Slides | `openslide-python`, `opencv-python-headless`, `pillow`, `tifffile` |
| ML / Science | `scikit-learn`, `scikit-image`, `scipy`, `numpy`, `pandas` |
| Storage | `h5py`, `google-cloud-storage` |
| Utilities | `tqdm`, `pyyaml`, `python-dotenv`, `loguru` |

> System package required:  
> `apt-get install -y openslide-tools libopenslide-dev`

---

## 7. Fetching Weights on the Server (without GCS)

If you do not have a GCS bucket yet, run:
```bash
# Downloads TITAN, CONCH, and SAM weights from HuggingFace
python download_weights.py

# To also push to GCS after download:
python download_weights.py --push-gcs --bucket gs://histo-titan-weights
```

---

## 8. Directory Structure on Server (after setup)

```
/app/  (or wherever you clone to)
├── weights/
│   ├── titan/
│   │   └── local_saved/          ← TITAN model (~4 GB)
│   └── sam/
│       └── sam_vit_h_4b8939.pth  ← SAM model (~2.6 GB)
├── model_weights/
│   └── conch_v1_5_pytorch_model.bin  ← CONCH encoder (~1.2 GB)
├── web_api/
│   └── main.py                   ← FastAPI entrypoint
└── titan_config.py
```

---

## 9. Test the API

```bash
curl -X POST "http://SERVER_IP:8080/analyze" \
  -F "file=@/path/to/slide.svs" \
  -H "accept: application/json"
```

---

## 10. Quick Reference Commands

```bash
# Check if weights exist
ls -lh weights/titan/local_saved/
ls -lh weights/sam/
ls -lh model_weights/

# Re-download only missing weights
python download_weights.py

# Start server manually
uvicorn web_api.main:app --host 0.0.0.0 --port 8080 --reload

# View logs
tail -f logs/titan_api.log
```
