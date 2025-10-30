from sqlalchemy import Column, Integer, String, Float, Text, DateTime  # ✅ added Float here
from datetime import datetime
from database import Base

class Patient(Base):
    __tablename__ = "patients"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    age = Column(Integer, nullable=False)
    condition = Column(String, nullable=False)
    ai_insight = Column(String, nullable=True)  #uvicorn main:app --reload

    # 🩺 New health-related fields
    phone_number = Column(String, nullable=True)
    bp = Column(String, nullable=True)               # e.g. "120/80"
    weight = Column(Float, nullable=True)            # in kg
    height = Column(Float, nullable=True)            # in cm
    personal_history = Column(Text, nullable=True)   # free text

    created_at = Column(DateTime, default=datetime.utcnow)

