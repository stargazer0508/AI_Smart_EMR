from pydantic import BaseModel
from typing import Optional

class PatientCreate(BaseModel):
    name: str
    age: int
    condition: str
    phone_number: Optional[str] = None
    bp: Optional[str] = None
    weight: Optional[float] = None
    height: Optional[float] = None
    personal_history: Optional[str] = None


