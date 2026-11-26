"""Local prototype API; no authentication. Do not expose publicly."""
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from .forecast import get_forecaster, ingredient_plan
from .rag import get_assistant
from .bookings import BookingDraft, BookingStore, extract

app = FastAPI(title='Catering AI Portfolio API', version='1.0.0', description='Synthetic-data local prototype. Not affiliated with or deployed by Marmelo Kitchen.')

class Question(BaseModel):
    question: str = Field(min_length=1,max_length=1500)

class Email(BaseModel):
    email: str = Field(min_length=1,max_length=10000)

class Approval(BaseModel):
    draft: BookingDraft
    approved: bool = False

@app.get('/health')
def health():
    return {'status':'ok','environment':'portfolio demo'}

@app.get('/forecast')
def forecast(weeks: int = Query(4,ge=1,le=12)):
    model = get_forecaster()
    predictions = model.forecast(weeks)
    return {'predictions': predictions, 'ingredient_plan': ingredient_plan(sum(p['predicted_guests'] for p in predictions)), 'selected_model':model.selected}

@app.get('/evaluation')
def evaluation():
    return get_forecaster().report()

@app.post('/assistant')
def assistant(request: Question):
    try: return get_assistant().answer(request.question)
    except ValueError as exc: raise HTTPException(422,str(exc)) from exc
    except Exception as exc: raise HTTPException(503,'Assistant unavailable; check local configuration and provider status.') from exc

@app.post('/bookings/extract')
def extract_booking(request: Email):
    try:
        draft,mode = extract(request.email)
        return {'draft':draft.model_dump(mode='json'), 'missing':draft.missing(), 'mode':mode}
    except ValueError as exc: raise HTTPException(422,str(exc)) from exc
    except Exception as exc: raise HTTPException(503,'Extraction unavailable; check configuration.') from exc

@app.post('/bookings/approve',status_code=201)
def approve(request: Approval):
    try: return {'id':BookingStore().save(request.draft,request.approved),'status':'Reviewed enquiry — not confirmed booking'}
    except ValueError as exc: raise HTTPException(422,str(exc)) from exc

@app.get('/bookings')
def bookings():
    return BookingStore().list()
