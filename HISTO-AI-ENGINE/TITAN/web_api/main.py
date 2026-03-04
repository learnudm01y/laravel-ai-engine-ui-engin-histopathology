"""
TITAN Clinical AI — FastAPI Web Server
=======================================
Start: uvicorn web_api.main:app --reload --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""

import os
import uuid
import json
import shutil
import asyncio
from pathlib import Path
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import (
    FastAPI, UploadFile, File, BackgroundTasks,
    HTTPException, WebSocket, WebSocketDisconnect
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, HTMLResponse

from .models import JobStatus, AnalysisResult
from .titan_service import TITANService
from .job_store import JobStore

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent
UPLOAD_DIR = BASE_DIR / "web_uploads"
OUTPUT_DIR = BASE_DIR / "web_outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


# ── App Lifecycle ──────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load heavy models once at startup — key advantage over Laravel."""
    print("🔄 Loading TITAN + CONCH models...")
    app.state.titan   = TITANService(base_dir=BASE_DIR)
    app.state.jobs    = JobStore()
    print("✅ Models loaded and ready.")
    yield
    print("🛑 Shutting down.")


app = FastAPI(
    title="TITAN Clinical AI",
    description="Whole Slide Image analysis REST API powered by TITAN & CONCH",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # restrict in production
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helpers ────────────────────────────────────────────────────────────────
def _run_pipeline(job_id: str, wsi_path: Path, titan: TITANService, jobs: JobStore):
    """Blocking pipeline — runs inside a thread pool via asyncio."""
    try:
        jobs.set(job_id, {"status": "patching", "progress": 10})
        patch_dir = OUTPUT_DIR / job_id / "patches"
        titan.patch_wsi(str(wsi_path), str(patch_dir))

        jobs.set(job_id, {"status": "extracting_features", "progress": 40})
        feat_dir = OUTPUT_DIR / job_id / "features"
        titan.extract_features(str(patch_dir), str(wsi_path.parent), str(feat_dir))

        jobs.set(job_id, {"status": "aggregating", "progress": 70})
        result = titan.aggregate_and_predict(str(feat_dir), wsi_path.stem)

        out_json = OUTPUT_DIR / job_id / "result.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2))

        jobs.set(job_id, {
            "status": "done",
            "progress": 100,
            "result": result,
            "result_path": str(out_json),
            "completed_at": datetime.utcnow().isoformat(),
        })

    except Exception as e:
        jobs.set(job_id, {"status": "error", "progress": 0, "error": str(e)})


# ── Routes ─────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse, tags=["Root"])
async def root():
    return """
    <h1>🏥 TITAN Clinical AI API</h1>
    <p>Visit <a href='/docs'>/docs</a> for the interactive API explorer.</p>
    """


@app.post("/api/upload", tags=["Analysis"])
async def upload_slide(file: UploadFile = File(...)):
    """Upload a WSI slide (.svs, .ndpi, .tiff)."""
    allowed = {".svs", ".ndpi", ".tiff", ".tif", ".mrxs", ".scn"}
    suffix = Path(file.filename).suffix.lower()
    if suffix not in allowed:
        raise HTTPException(400, f"Unsupported file type: {suffix}. Allowed: {allowed}")

    job_id   = str(uuid.uuid4())
    dest_dir = UPLOAD_DIR / job_id
    dest_dir.mkdir(parents=True)
    dest     = dest_dir / file.filename

    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    return {"job_id": job_id, "filename": file.filename, "status": "uploaded"}


@app.post("/api/analyze/{job_id}", tags=["Analysis"])
async def start_analysis(job_id: str, background_tasks: BackgroundTasks):
    """Start the TITAN pipeline on an already-uploaded slide."""
    slide_dir = UPLOAD_DIR / job_id
    if not slide_dir.exists():
        raise HTTPException(404, "Job ID not found. Upload a slide first.")

    slides = list(slide_dir.glob("*"))
    if not slides:
        raise HTTPException(400, "No slide file found for this job.")

    wsi_path = slides[0]
    app.state.jobs.set(job_id, {"status": "queued", "progress": 0})

    # Run heavy pipeline in thread pool so FastAPI stays responsive
    background_tasks.add_task(
        asyncio.get_event_loop().run_in_executor,
        None,
        _run_pipeline,
        job_id, wsi_path, app.state.titan, app.state.jobs
    )

    return {"job_id": job_id, "status": "queued", "ws_url": f"/ws/{job_id}"}


@app.get("/api/status/{job_id}", tags=["Analysis"])
async def get_status(job_id: str):
    """Poll job status (alternative to WebSocket)."""
    info = app.state.jobs.get(job_id)
    if info is None:
        raise HTTPException(404, "Job not found.")
    return info


@app.get("/api/results/{job_id}", tags=["Results"])
async def get_results(job_id: str):
    """Get final results JSON for a completed job."""
    info = app.state.jobs.get(job_id)
    if info is None:
        raise HTTPException(404, "Job not found.")
    if info["status"] != "done":
        raise HTTPException(400, f"Job not done yet. Status: {info['status']}")
    return info.get("result", {})


@app.delete("/api/jobs/{job_id}", tags=["Cleanup"])
async def delete_job(job_id: str):
    """Delete uploaded slide and output data."""
    for base in (UPLOAD_DIR, OUTPUT_DIR):
        folder = base / job_id
        if folder.exists():
            shutil.rmtree(folder)
    app.state.jobs.delete(job_id)
    return {"deleted": job_id}


# ── WebSocket — Real-time progress ─────────────────────────────────────────

@app.websocket("/ws/{job_id}")
async def websocket_progress(websocket: WebSocket, job_id: str):
    """
    Connect to receive real-time pipeline progress updates.
    Sends JSON: {"status": "...", "progress": 0-100, ...}
    """
    await websocket.accept()
    try:
        while True:
            info = app.state.jobs.get(job_id)
            if info is None:
                await websocket.send_json({"error": "Job not found"})
                break
            await websocket.send_json(info)
            if info["status"] in ("done", "error"):
                break
            await asyncio.sleep(1.5)
    except WebSocketDisconnect:
        pass
    finally:
        await websocket.close()
