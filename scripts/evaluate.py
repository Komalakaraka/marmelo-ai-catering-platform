"""Reproduce local forecast and retrieval evaluation. No network or paid API."""
import sys
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from catering_ai.forecast import DemandForecaster
from catering_ai.rag import CateringAssistant, FALLBACK

cases=[('What information is needed for a quotation?','quotations.txt'),('Can I order vegan boxed meals?','menus.txt'),('Do you handle film shoots?','services.txt'),('What are venue access restrictions for delivery?','delivery.txt'),('quantum entanglement astrophysics',None),('Is it nut-free?','menus.txt')]
assistant=CateringAssistant()
results=[]
for question,expected in cases:
    answer=assistant.answer(question)
    passed=expected in answer['sources'] if expected else answer['answer']==FALLBACK
    results.append({'question':question,'expected_source':expected,'retrieved_sources':answer['sources'],'passed':passed})
report={'scope':'Synthetic data; local retrieval smoke cases, not LLM answer quality or commercial performance.', 'forecast':DemandForecaster().report(),'retrieval':{'passed':sum(r['passed'] for r in results),'total':len(results),'cases':results}}
path=ROOT/'docs'/'evaluation_results.json'
path.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'selected_model':report['forecast']['selected_model'],'test':report['forecast']['test'],'baseline':report['forecast']['test_baseline'],'retrieval_passed':report['retrieval']['passed'],'retrieval_total':len(results)},indent=2))
