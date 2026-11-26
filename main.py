import os
import json
import sqlite3
import base64
from typing import List, Optional, Dict, Any, Union
from fastapi import FastAPI, HTTPException, status, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
import numpy as np

from face_engine import FaceRecognitionEngine

# Storage & DB setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOADS_DIR = os.path.join(DATA_DIR, "uploads")
os.makedirs(UPLOADS_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "quickpic_faces.db")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS face_embeddings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id TEXT NOT NULL,
            photo_id TEXT NOT NULL,
            album_id TEXT,
            album_name TEXT,
            photo_url TEXT NOT NULL,
            face_index INTEGER NOT NULL,
            bbox TEXT,
            embedding BLOB NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_event_id ON face_embeddings (event_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_photo_id ON face_embeddings (photo_id)')
    conn.commit()
    conn.close()

init_db()

# Initialize InsightFace Engine (buffalo_sc: 14MB lightweight ArcFace model, ideal for 512MB RAM)
MODEL_NAME = os.environ.get("MODEL_NAME", "buffalo_sc")
engine = FaceRecognitionEngine(model_name=MODEL_NAME, ctx_id=0, det_size=(640, 640))

app = FastAPI(
    title="QuickPic Deep Face Recognition Service",
    description="InsightFace ArcFace 512-dim embedding extraction, SCRFD group-photo face detection, and vectorized Cosine Similarity search.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {
        "status": "online",
        "service": "QuickPic ArcFace Face Recognition API",
        "model": f"InsightFace {MODEL_NAME} (ArcFace 512-dim)",
        "accuracy": "~99.5% LFW",
        "memory_profile": "512MB RAM friendly",
        "health_check": "/health"
    }

# Pydantic Schemas
class DetectEmbedRequest(BaseModel):
    user_id: Optional[str] = "usr_guest"
    image_base64: Optional[str] = None
    image_path: Optional[str] = None

class MatchRequest(BaseModel):
    user_id: Optional[str] = "usr_guest"
    group_id: str
    target_embeddings: List[List[float]] # Supports 1 to 3 selfies (Front, Left, Right)
    group_photos: List[Dict[str, Any]]
    threshold: Optional[float] = Field(default=0.45, ge=0.0, le=1.0)
    review_threshold: Optional[float] = Field(default=0.38, ge=0.0, le=1.0)

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "QuickPic-ArcFace-AI-Engine",
        "model": "InsightFace buffalo_l (ResNet50 + SCRFD)",
        "embedding_dim": 512,
        "accuracy": "~99.8% LFW",
    }

@app.post("/api/v1/faces/detect-and-embed")
async def detect_and_embed(
    req: Optional[DetectEmbedRequest] = None,
    file: Optional[UploadFile] = File(None)
):
    """
    Extracts 512-d normalized ArcFace embedding from an image (file upload, base64, or local path).
    """
    try:
        if file is not None:
            image_bytes = await file.read()
            result = engine.detect_and_embed(image_bytes)
        elif req and req.image_path and os.path.exists(req.image_path):
            result = engine.detect_and_embed(req.image_path)
        elif req and req.image_base64:
            b64_data = req.image_base64
            if "," in b64_data:
                b64_data = b64_data.split(",")[1]
            image_bytes = base64.b64decode(b64_data)
            result = engine.detect_and_embed(image_bytes)
        else:
            raise HTTPException(status_code=400, detail="Must provide an image file, valid image_path, or image_base64")

        return {
            "status": "success",
            "face_count": result["face_count"],
            "embedding": result["embedding"],
            "confidence": result["confidence"],
            "faces": result["faces"],
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Face embedding extraction failed: {str(e)}",
        )

@app.post("/api/v1/faces/match")
def match_faces(req: MatchRequest):
    """
    Calculates Cosine Similarity between target selfie embedding(s) and all photos in the event.
    """
    try:
        results = engine.match_faces_in_group(
            target_embeddings=req.target_embeddings,
            group_photos_embeddings=req.group_photos,
            threshold=req.threshold or 0.45,
            review_threshold=req.review_threshold or 0.38,
        )
        high = results["high_confidence"]
        review = results["review"]
        return {
            "status": "success",
            "group_id": req.group_id,
            "match_count": len(high),
            "review_count": len(review),
            "matches": high,
            "review_matches": review,
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Matching calculation failed: {str(e)}",
        )

@app.post("/api/v1/events/{event_id}/upload-photo")
async def index_event_photo(
    event_id: str,
    photo_id: str = Form(...),
    album_id: str = Form(""),
    album_name: str = Form(""),
    photo_url: str = Form(""),
    file: Optional[UploadFile] = File(None),
    local_path: Optional[str] = Form(None),
):
    """
    Extracts and indexes 512-d ArcFace embeddings into the persistent SQLite event database.
    """
    try:
        if file is not None:
            image_bytes = await file.read()
            saved_filename = f"{event_id}_{photo_id}_{file.filename}"
            saved_path = os.path.join(UPLOADS_DIR, saved_filename)
            with open(saved_path, "wb") as f_out:
                f_out.write(image_bytes)
            final_url = photo_url if photo_url else saved_path
            result = engine.detect_and_embed(image_bytes)
        elif local_path and os.path.exists(local_path):
            final_url = photo_url if photo_url else local_path
            result = engine.detect_and_embed(local_path)
        else:
            raise HTTPException(status_code=400, detail="Either file upload or local_path is required")

        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM face_embeddings WHERE event_id = ? AND photo_id = ?", (event_id, photo_id))

        indexed_count = 0
        for idx, f in enumerate(result["faces"]):
            emb_bytes = np.array(f["embedding"], dtype=np.float32).tobytes()
            cursor.execute('''
                INSERT INTO face_embeddings 
                (event_id, photo_id, album_id, album_name, photo_url, face_index, bbox, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (event_id, photo_id, album_id, album_name, final_url, idx, json.dumps(f["bbox"]), emb_bytes))
            indexed_count += 1

        conn.commit()
        conn.close()

        return {
            "status": "success",
            "event_id": event_id,
            "photo_id": photo_id,
            "detected_faces": result["face_count"],
            "indexed_faces": indexed_count,
            "photo_url": final_url,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/events/{event_id}/search")
async def search_event(
    event_id: str,
    selfies: List[UploadFile] = File(default=[]),
    selfie_paths: Optional[str] = Form(None),
    threshold: float = Form(0.45),
    review_threshold: float = Form(0.38),
):
    """
    Performs multi-selfie cosine matching against indexed event photos.
    """
    try:
        selfie_embeddings = []
        if selfies:
            for s in selfies:
                b = await s.read()
                res = engine.detect_and_embed(b)
                if res["face_detected"]:
                    selfie_embeddings.append(res["embedding"])

        if selfie_paths:
            for p in selfie_paths.split(","):
                p_clean = p.strip()
                if os.path.exists(p_clean):
                    res = engine.detect_and_embed(p_clean)
                    if res["face_detected"]:
                        selfie_embeddings.append(res["embedding"])

        if not selfie_embeddings:
            return {
                "status": "no_face_detected",
                "matched_photos": [],
                "review_photos": [],
                "message": "No face detected in selfie image. Please retake with frontal face and good lighting."
            }

        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute('''
            SELECT photo_id, album_id, album_name, photo_url, embedding 
            FROM face_embeddings 
            WHERE event_id = ?
        ''', (event_id,))
        rows = cursor.fetchall()
        conn.close()

        if not rows:
            return {
                "status": "no_event_photos",
                "matched_photos": [],
                "review_photos": [],
                "message": "No photos have been uploaded for this event yet."
            }

        # Build group photos structure for engine
        photo_dict: Dict[str, Dict[str, Any]] = {}
        for photo_id, album_id, album_name, photo_url, emb_blob in rows:
            if photo_id not in photo_dict:
                photo_dict[photo_id] = {
                    "photo_id": photo_id,
                    "album_id": album_id,
                    "album_name": album_name,
                    "url": photo_url,
                    "faces": [],
                }
            emb = np.frombuffer(emb_blob, dtype=np.float32).tolist()
            photo_dict[photo_id]["faces"].append({"embedding": emb})

        results = engine.match_faces_in_group(
            target_embeddings=selfie_embeddings,
            group_photos_embeddings=list(photo_dict.values()),
            threshold=threshold,
            review_threshold=review_threshold,
        )

        return {
            "status": "success",
            "event_id": event_id,
            "scanned_faces": len(rows),
            "selfies_count": len(selfie_embeddings),
            "matched_count": len(results["high_confidence"]),
            "review_count": len(results["review"]),
            "matched_photos": results["high_confidence"],
            "review_photos": results["review"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/events/{event_id}/stats")
def get_stats(event_id: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COUNT(DISTINCT photo_id), COUNT(*) FROM face_embeddings WHERE event_id = ?", (event_id,))
    photos, faces = c.fetchone()
    conn.close()
    return {"event_id": event_id, "photos_indexed": photos or 0, "faces_indexed": faces or 0}

@app.delete("/api/v1/events/{event_id}")
def clear_event(event_id: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM face_embeddings WHERE event_id = ?", (event_id,))
    deleted = c.rowcount
    conn.commit()
    conn.close()
    return {"status": "success", "deleted_faces": deleted}

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
