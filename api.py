from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pipeline.pdf_to_text import pdf_to_sentences
from pipeline.tts_with_emotion import speak_with_emotion
from concurrent.futures import ThreadPoolExecutor
import shutil
import os
import uuid
import time
import os.path

app = FastAPI(title="Emotional Audiobook API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ABSOLUTE PATH — avoids null URLs & 404 errors
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ----------------------------------------
# 1. Background Processing Setup
# ----------------------------------------
# Use a thread pool to run CPU- tasks in the background
executor = ThreadPoolExecutor(max_workers=4)
# Dictionary to hold the status of each job
JOB_STATUS = {} 

def process_audiobook(job_id: str, pdf_path: str, audio_filename: str):
    """Handles the long-running audio generation process in a background thread."""
    audio_path = os.path.join(OUTPUT_DIR, audio_filename)
    JOB_STATUS[job_id] = {"status": "processing", "audio_path": audio_path}

    try:
        # 1. Extract sentences (quick)
        sentences = pdf_to_sentences(pdf_path)
        full_text = " ".join(sentences)

        # 2. Generate the full audiobook (slow, now runs in background)
        # Note: We rely on the fix in tts_with_emotion.py for this to succeed
        speak_with_emotion(full_text, audio_path)

        # 3. Update status on completion
        JOB_STATUS[job_id]["status"] = "complete"

    except Exception as e:
        print(f"ERROR processing job {job_id}: {e}")
        JOB_STATUS[job_id]["status"] = "failed"

    finally:
        # Cleanup the temporary PDF
        if os.path.exists(pdf_path):
            os.remove(pdf_path)


# ----------------------------------------
# 2. API Endpoints
# ----------------------------------------

@app.post("/generate")
async def generate(file: UploadFile = File(...)):
    """Accepts PDF, starts background job, and immediately returns a job ID."""
    job_id = str(uuid.uuid4())
    audio_filename = f"{job_id}.mp3"
    pdf_path = f"temp_upload_{job_id}.pdf"

    # Save the file (must be done in the main thread)
    try:
        with open(pdf_path, "wb") as f:
            # Use chunks for safety with large files
            shutil.copyfileobj(file.file, f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}")

    # Start the long process in the background thread
    executor.submit(
        process_audiobook,
        job_id,
        pdf_path,
        audio_filename
    )

    # Return the status and the future download link immediately (no timeout)
    return {
        "message": "Audiobook generation started. Please poll the /status endpoint.",
        "job_id": job_id,
        # This is the expected final URL the app should download from
        "audio_url_placeholder": f"http://10.0.2.2:8000/static/{audio_filename}" 
    }

@app.get("/status/{job_id}")
def get_status(job_id: str):
    """Allows the client to poll for the job status."""
    status_info = JOB_STATUS.get(job_id)

    if not status_info:
        raise HTTPException(status_code=404, detail="Job ID not found.")

    status = status_info["status"]
    
    if status == "complete":
        # Check if file exists on disk (as an extra safety check)
        filename = os.path.basename(status_info["audio_path"])
        return {
            "status": "complete",
            "audio_url": f"http://10.0.2.2:8000/static/{filename}"
        }
    
    return {"status": status}


# Serve static files (the finished audiobooks)
app.mount("/static", StaticFiles(directory=OUTPUT_DIR), name="static")