🧠 AI Smart EMR — Intelligent Clinical Dashboard

AI Smart EMR is an advanced, AI-powered Electronic Medical Record (EMR) system designed to assist doctors and healthcare professionals in efficiently managing patient data and generating AI-assisted diagnosis suggestions.

This system integrates voice-to-text transcription (Whisper model), ClinicalBERT-based medical understanding, and interactive dashboards with real-time analytics to provide faster, smarter, and multilingual clinical insights — including support for Telugu–English mixed consultations.


🚀 Key Features
🏥 Smart Patient Management

Add, edit, or delete patient records with structured fields such as:

Name, Age, Condition/Symptoms

Phone Number, BP, Weight, Height, and Personal History

Automatically generates AI Insights based on the entered symptoms using ClinicalBERT.

🎙️ Voice-to-Text Consultations

Doctors can upload consultation audio recordings.

Uses the Whisper model to accurately transcribe voice consultations to text.

Supports bilingual input (Telugu + English).

🤖 AI-Powered Diagnosis & Treatment Suggestions

Integrated ClinicalBERT model for medical text understanding.

Suggests possible diagnoses, treatments, and tests for given symptoms.

Includes custom fine-tuned bilingual model for domain-specific accuracy.

📊 Interactive Dashboards

Real-time charts and statistics:

Age distribution

Condition-wise patient counts

Average age per condition

Patient registration trends over time

🌐 Frontend Integration

Responsive and clean web UI built using HTML, CSS, and JavaScript.

Dynamic search, live AI suggestions, and modals for patient updates.

Fetches and displays live data from the FastAPI backend.


+--------------------+
|  Frontend (HTML/JS)|
|  - Patient form    |
|  - Charts (Chart.js)|
|  - Voice upload UI |
+----------+---------+
           |
           v
+--------------------------+
| FastAPI Backend          |
|  - CRUD API (Patients)   |
|  - /analyze (ClinicalBERT)|
|  - /transcribe (Whisper) |
|  - SQLite (SQLAlchemy)   |
+----------+---------------+
           |
           v
+--------------------------+
| AI Models Layer          |
|  - Whisper (audio → text)|
|  - ClinicalBERT (text → AI insight) |
|  - Fine-tuned bilingual dataset     |
+--------------------------+


🧠 How the AI Works

1. Symptom Input / Voice Recording

   Doctor enters text or uploads a recorded consultation.

2. Transcription (Whisper Model)

   Converts audio to text, handling mixed Telugu-English speech.

3. Clinical Analysis (ClinicalBERT)

   Fine-tuned model classifies the text into one of 5 medical domains:

   Respiratory infection

   Gastrointestinal issue

   Cardiac issue

   Neurological issue

   General viral infection

   Generates a probable diagnosis, treatment recommendation, and test suggestion.

4. Frontend Display

    Real-time AI feedback appears below the input box.

    Data visualizations auto-update on every addition or modification.








⚙️ Tech Stack
Layer	Technology Used

  **Frontend**	HTML, CSS, JavaScript (Vanilla JS + Bootstrap)
  
  **Backend**	FastAPI (Python)
  
  **Database**	SQLite (via SQLAlchemy ORM)
  
  **AI Models**	Whisper (voice transcription), ClinicalBERT (text analysis), Fine-tuned BERT
  
  **NLP Libraries**	Transformers, Torch, Sentence Transformers
  
  **Data Augmentation**	Deep Translator (for bilingual Telugu-English expansion)
  
  **Visualization**	Chart.js
  
  **Environment**	Python 3.13 (venv setup)
