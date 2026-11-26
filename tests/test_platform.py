import pytest
from fastapi.testclient import TestClient
from catering_ai.forecast import DemandForecaster, ingredient_plan
from catering_ai.rag import CateringAssistant, FALLBACK
from catering_ai.bookings import BookingDraft, BookingStore, extract
from catering_ai.api import app

EMAIL = 'Corporate event in London on 15 December 2026 for 85 guests. Breakfast and lunch, 10 vegetarian and 5 vegan meals. Budget £2,500.'

@pytest.fixture(autouse=True)
def local_mode(monkeypatch,tmp_path):
    monkeypatch.setenv('USE_OPENAI','false')
    monkeypatch.setenv('USE_FAISS','false')
    monkeypatch.setenv('USE_LANGCHAIN_SPLITTER','false')
    monkeypatch.setenv('BOOKING_DB',str(tmp_path/'test.db'))


def test_forecast_and_report():
    m=DemandForecaster()
    p=m.forecast(4)
    assert len(p)==4 and all(x['predicted_guests']>=0 for x in p)
    assert p[0]['week_start'] > m.df.week_start.iloc[-1].strftime('%Y-%m-%d')
    assert len(m.report()['test_rows'])==12
    assert m.report()['test']['mae']>=0
    assert m.selected==min(m.validation,key=lambda k:m.validation[k]['mae'])


def test_inventory():
    rice=ingredient_plan(100,{'rice':2},0)[0]
    assert rice['required_kg']==7.5 and rice['purchase_kg']==5.5
    assert ingredient_plan(100,{'rice':100},0)[0]['purchase_kg']==0


def test_rag_sources():
    answer=CateringAssistant().answer('What information is needed for a quotation?')
    assert 'quotations.txt' in answer['sources'] and 'quotation' in answer['answer'].lower()


def test_rag_unknown_and_allergen():
    assistant=CateringAssistant()
    assert assistant.answer('quantum entanglement astrophysics')['answer']==FALLBACK
    assert 'verify allergens' in assistant.answer('Is it nut-free?')['answer']


def test_extraction():
    d,mode=extract(EMAIL,use_openai=False)
    assert d.guest_count==85 and d.budget_gbp==2500 and d.location=='London'
    assert str(d.event_date)=='2026-12-15' and not d.missing()
    assert d.vegan_meals==5 and d.vegetarian_meals==10 and d.meals==['Breakfast','Lunch']
    assert 'no LLM' in mode


def test_missing_and_invalid():
    d,_=extract('Please send more details.',use_openai=False)
    assert len(d.missing())==4
    with pytest.raises(ValueError): BookingDraft(guest_count=2,vegan_meals=5)


def test_staff_approval(tmp_path):
    store=BookingStore(tmp_path/'own.db')
    draft,_=extract(EMAIL,use_openai=False)
    with pytest.raises(ValueError): store.save(draft,False)
    with pytest.raises(ValueError): store.save(BookingDraft(),True)
    assert store.list()==[]
    assert store.save(draft,True)==1
    assert store.list()[0]['guest_count']==85


def test_api():
    with TestClient(app) as c:
        assert c.get('/health').status_code==200
        assert len(c.get('/forecast?weeks=2').json()['predictions'])==2
        assert c.get('/forecast?weeks=0').status_code==422
        assert c.get('/evaluation').status_code==200
        assert c.post('/assistant',json={'question':'What about delivery setup?'}).status_code==200
        r=c.post('/bookings/extract',json={'email':EMAIL})
        assert r.status_code==200
        draft=r.json()['draft']
        assert c.post('/bookings/approve',json={'draft':draft}).status_code==422
        assert c.post('/bookings/approve',json={'draft':draft,'approved':True}).status_code==201
        assert len(c.get('/bookings').json())==1
