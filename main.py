# main.py
from fastapi import FastAPI, Depends, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.requests import Request
from sqlalchemy.orm import Session
import tempfile
import os
from ai_clinicalbert import analyze_with_clinicalbert


# Local imports
import models
import schemas
from database import engine, SessionLocal
from ai_insights import generate_ai_insight
from speech_to_text import transcribe_audio
from clinical_analysis import analyze_medical_text

# Debug: confirm which file is running
print("🚀 Running FastAPI MAIN from:", os.path.abspath(__file__))

# Create database tables
models.Base.metadata.create_all(bind=engine)

# Initialize FastAPI app
app = FastAPI(title="AI Smart EMR - Patient Records (with ML + Voice & Clinical AI)")

# Enable CORS (allow frontend access)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static + templates setup
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


# ---------- DATABASE DEPENDENCY ---------- #
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ---------- ROUTES ---------- #

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    """Serve the main dashboard."""
    return templates.TemplateResponse("index.html", {"request": request})


# --- Create Patient ---
@app.post("/patients/")
def create_patient(patient: schemas.PatientCreate, db: Session = Depends(get_db)):
    ai_insight = generate_ai_insight(patient.name, patient.age, patient.condition)

    db_patient = models.Patient(
        name=patient.name,
        age=patient.age,
        condition=patient.condition,
        ai_insight=ai_insight,
        phone_number=patient.phone_number,
        bp=patient.bp,
        weight=patient.weight,
        height=patient.height,
        personal_history=patient.personal_history,
    )

    db.add(db_patient)
    db.commit()
    db.refresh(db_patient)
    return db_patient


# --- Get All Patients ---
@app.get("/patients/")
def get_patients(db: Session = Depends(get_db)):
    """Fetch all patient records."""
    return db.query(models.Patient).all()


# --- Update Patient ---
@app.put("/patients/{patient_id}")
def update_patient(patient_id: int, updated: schemas.PatientCreate, db: Session = Depends(get_db)):
    db_patient = db.query(models.Patient).filter(models.Patient.id == patient_id).first()
    if not db_patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    db_patient.name = updated.name
    db_patient.age = updated.age
    db_patient.condition = updated.condition
    db_patient.phone_number = updated.phone_number
    db_patient.bp = updated.bp
    db_patient.weight = updated.weight
    db_patient.height = updated.height
    db_patient.personal_history = updated.personal_history

    # Refresh AI insights
    db_patient.ai_insight = generate_ai_insight(updated.name, updated.age, updated.condition)

    db.commit()
    db.refresh(db_patient)
    return db_patient


# --- Delete Patient ---
@app.delete("/patients/{patient_id}")
def delete_patient(patient_id: int, db: Session = Depends(get_db)):
    patient = db.query(models.Patient).filter(models.Patient.id == patient_id).first()
    if patient:
        db.delete(patient)
        db.commit()
        return {"message": f"Patient {patient_id} deleted"}
    raise HTTPException(status_code=404, detail="Patient not found")


# --- Transcribe Audio (Whisper) ---
@app.post("/transcribe_audio/")
async def transcribe_endpoint(file: UploadFile = File(...)):
    """Transcribe uploaded voice file into text using Whisper."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    result = transcribe_audio(tmp_path)
    return result


# --- Analyze Clinical Text (ClinicalBERT) ---
from pydantic import BaseModel

class AnalyzeRequest(BaseModel):
    text: str

@app.post("/analyze/")
def analyze_clinical_text(req: AnalyzeRequest):
    """Analyze text from frontend"""
    result = analyze_with_clinicalbert(req.text)
    return result




# ---------- RUN MANUALLY ----------
# Run with: uvicorn main:app --reload
