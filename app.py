"""Run: streamlit run app.py. Local demo only, no real company data."""
import json
import pandas as pd
import streamlit as st
from catering_ai.config import enabled
from catering_ai.forecast import get_forecaster, ingredient_plan
from catering_ai.rag import get_assistant
from catering_ai.bookings import BookingDraft, BookingStore, extract

st.set_page_config(page_title='Catering Intelligence | AI Portfolio', page_icon='🍽️', layout='wide')
st.title('Catering Intelligence Platform')
st.caption('Independent portfolio prototype inspired by catering workflows • fictional policies and synthetic data • not an official Marmelo Kitchen system')
st.sidebar.header('Demo settings')
st.sidebar.info('OpenAI mode: '+('enabled (external API; charges may apply)' if enabled('USE_OPENAI') else 'disabled — local retrieval and rule-based extraction'))
st.sidebar.warning('Use fictional data only. No real emails, personal details or allergen advice.')
forecast_tab, rag_tab, booking_tab = st.tabs(['Demand & inventory','Catering assistant','Enquiry automation'])
with forecast_tab:
    model = get_forecaster()
    report = model.report()
    weeks = st.slider('Forecast horizon (weeks)',1,12,4)
    preds = pd.DataFrame(model.forecast(weeks))
    cols = st.columns(3)
    cols[0].metric('Selected model', model.selected)
    cols[1].metric('Holdout MAE (guests)',report['test']['mae'])
    cols[2].metric('Predicted total guests',int(preds.predicted_guests.sum()))
    st.subheader('Weekly demand forecast')
    st.caption('Historical dataset ends in 2025. Forecast starts after the last synthetic observation, not today.')
    hist = model.df.tail(24).rename(columns={'guests':'Historical'})[['week_start','Historical']]
    future = preds.rename(columns={'predicted_guests':'Forecast'}); future['week_start']=pd.to_datetime(future.week_start)
    chart = pd.concat([hist,future],ignore_index=True).set_index('week_start')
    st.line_chart(chart)
    st.dataframe(preds,hide_index=True)
    st.subheader('Illustrative ingredient purchasing calculator')
    buffer = st.slider('Planning buffer (%)',0,50,5)
    stock = {name: st.number_input(f'{name.title()} stock (kg)',min_value=0.0,value=0.0,key=f'stock_{name}') for name in ['rice','vegetables','fruit','protein']}
    st.dataframe(pd.DataFrame(ingredient_plan(int(preds.predicted_guests.sum()),stock,buffer)),hide_index=True)
    st.caption('Illustrative portion assumptions only; not optimised recipes or validated purchasing advice.')
    with st.expander('Model evaluation and methodology'):
        st.dataframe(pd.DataFrame(report['validation']).T)
        st.write('Holdout results:',report['test'],'Last-week baseline:',report['test_baseline'])
        st.line_chart(pd.DataFrame(report['test_rows']).set_index('week_start'))
        st.write(report['evaluation'])
with rag_tab:
    st.subheader('Document-grounded catering assistant')
    st.caption('Local mode retrieves excerpts; optional OpenAI mode generates answers using retrieved context.')
    question = st.text_input('Question', 'What information is needed for a catering quotation?', max_chars=1500)
    if st.button('Ask assistant'):
        try:
            result = get_assistant().answer(question)
            st.write(result['answer'])
            st.caption(result['mode'])
            st.write('Retrieved sources:', ', '.join(result['sources']) or 'None')
        except Exception as exc:
            st.error('Assistant unavailable. Check settings and try again with demo data.')
with booking_tab:
    st.subheader('Extract and review catering enquiry')
    email = st.text_area('Fictional email', 'Hi, we need catering for a corporate event in London on 15 December 2026 for 85 guests. Breakfast and lunch, including 10 vegetarian and 5 vegan meals. Budget £2,500.',height=130,max_chars=10000)
    if st.button('Extract draft'):
        try:
            draft,mode = extract(email)
            st.session_state['draft_json'] = json.dumps(draft.model_dump(mode='json'),indent=2)
            st.session_state['extract_mode'] = mode
            st.session_state['approved'] = False
        except Exception:
            st.error('Extraction failed. Check input and configuration.')
    if 'draft_json' in st.session_state:
        st.caption(st.session_state.get('extract_mode',''))
        edited = st.text_area('Review and correct JSON before saving',key='draft_json',height=300)
        approved = st.checkbox('I reviewed the draft and approve saving this fictional enquiry.',key='approved')
        if st.button('Save reviewed enquiry',disabled=not approved):
            try:
                draft=BookingDraft.model_validate_json(edited)
                id_=BookingStore().save(draft,approved)
                st.success(f'Saved enquiry #{id_} — not a confirmed booking.')
            except ValueError as exc: st.error(str(exc))
    st.subheader('Reviewed enquiries')
    if st.button('Refresh records'):
        st.rerun()
    st.dataframe(pd.DataFrame(BookingStore().list()),hide_index=True)
