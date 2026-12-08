import streamlit as st
import pandas as pd
import altair as alt
import joblib
import json

st.set_page_config(page_title='Hotel Booking Cancellation', layout='wide')
st.title('Hotel Booking Cancellation Prediction')
st.caption('Guest profile fields (name, email, phone, city) created in this project are synthetic (Faker) and are not used by this app.')

MONTHS = ['January','February','March','April','May','June','July','August','September','October','November','December']

@st.cache_resource
def load_model():
    return joblib.load('best_model.pkl')

@st.cache_data
def load_data():
    return pd.read_csv('dashboard_data.csv')

model = load_model()
data = load_data()
feature_cols = json.load(open('feature_columns.json'))
defaults = json.load(open('feature_defaults.json'))
options = json.load(open('input_options.json'))
metrics = json.load(open('model_metrics.json'))

def bar(series, order=None):
    plot_df = series.reset_index()
    plot_df.columns = ['category', 'rate']
    plot_df['category'] = plot_df['category'].astype(str)
    sort_order = order if order else list(plot_df['category'])
    chart = alt.Chart(plot_df).mark_bar().encode(
        x=alt.X('category:N', sort=sort_order, title=None),
        y=alt.Y('rate:Q', title='Cancellation rate (%)'),
        tooltip=['category', 'rate']
    ).properties(height=250, width='container')
    st.altair_chart(chart)

def rate(col):
    return (data.groupby(col)['is_canceled'].mean() * 100).round(1)

# ---------------- 1. Dashboard ----------------
st.header('1. Hotel Booking Dashboard')
k1, k2, k3, k4 = st.columns(4)
k1.metric('Total bookings', f'{len(data):,}')
k2.metric('Cancellation rate', f'{data.is_canceled.mean():.1%}')
k3.metric('Avg lead time (days)', f'{data.lead_time.mean():.0f}')
k4.metric('Avg daily rate (ADR)', f'{data.adr.mean():.0f}')

c1, c2 = st.columns(2)
with c1:
    st.subheader('By hotel')
    bar(rate('hotel'))
    st.subheader('By deposit type')
    bar(rate('deposit_type'))
with c2:
    st.subheader('By market segment')
    bar(rate('market_segment'))
    st.subheader('By lead time (days)')
    labels = ['0-7', '8-30', '31-90', '91-180', '180+']
    bucket = pd.cut(data['lead_time'], [-1, 7, 30, 90, 180, 1000], labels=labels)
    bar((data.groupby(bucket, observed=True)['is_canceled'].mean() * 100).round(1), labels)

st.subheader('By arrival month')
bar(rate('arrival_date_month').reindex(MONTHS), MONTHS)

# ---------------- 2. Model ----------------
st.header('2. Selected Model and Performance')
st.write('Selected model: **' + metrics['model_name'] + '**')
all_models = pd.DataFrame(metrics['all_models']).T
st.dataframe(all_models.style.format('{:.3f}'))
st.caption('All models are evaluated on the same real hold-out test data.')

# ---------------- 3. Prediction ----------------
st.header('3. Predict a Booking')
a1, a2, a3 = st.columns(3)
with a1:
    hotel = st.selectbox('Hotel', options['hotel'])
    arrival_month = st.selectbox('Arrival month', MONTHS)
    lead_time = st.number_input('Lead time (days)', min_value=0, max_value=737, value=70)
    adr = st.number_input('Average daily rate (ADR)', min_value=1.0, max_value=500.0, value=100.0)
    adults = st.number_input('Adults', min_value=1, max_value=10, value=2)
with a2:
    deposit_type = st.selectbox('Deposit type', options['deposit_type'])
    market_segment = st.selectbox('Market segment', options['market_segment'])
    customer_type = st.selectbox('Customer type', options['customer_type'])
    children = st.number_input('Children', min_value=0, max_value=5, value=0)
    is_repeated_guest = st.selectbox('Repeated guest', ['No', 'Yes'])
with a3:
    week_nights = st.number_input('Week nights', min_value=0, max_value=30, value=2)
    weekend_nights = st.number_input('Weekend nights', min_value=0, max_value=20, value=1)
    special_requests = st.number_input('Special requests', min_value=0, max_value=5, value=0)
    booking_changes = st.number_input('Booking changes', min_value=0, max_value=10, value=0)
    previous_cancellations = st.number_input('Previous cancellations', min_value=0, max_value=20, value=0)
    parking = st.number_input('Car parking spaces', min_value=0, max_value=4, value=0)

row = {c: float(defaults[c]) for c in feature_cols}

def set_num(name, value):
    if name in row:
        row[name] = float(value)

def set_group(prefix, choice):
    for c in feature_cols:
        if c.startswith(prefix + '_'):
            row[c] = 0
    key = prefix + '_' + choice
    if key in row:
        row[key] = 1

set_num('hotel', 1 if hotel == 'City Hotel' else 0)
set_num('lead_time', lead_time)
set_num('adr', adr)
set_num('adults', adults)
set_num('children', children)
set_num('stays_in_week_nights', week_nights)
set_num('stays_in_weekend_nights', weekend_nights)
set_num('total_of_special_requests', special_requests)
set_num('booking_changes', booking_changes)
set_num('previous_cancellations', previous_cancellations)
set_num('required_car_parking_spaces', parking)
set_num('is_repeated_guest', 1 if is_repeated_guest == 'Yes' else 0)
set_num('arrival_date_week_number', min(53, int(MONTHS.index(arrival_month) * 4.35) + 2))
set_group('arrival_date_month', arrival_month)
set_group('deposit_type', deposit_type)
set_group('market_segment', market_segment)
set_group('customer_type', customer_type)

if st.button('Predict Cancellation'):
    X_pred = pd.DataFrame([row])[feature_cols]
    pred = int(model.predict(X_pred)[0])
    prob = float(model.predict_proba(X_pred)[0][1])

    st.subheader('Prediction')
    r1, r2 = st.columns(2)
    r1.metric('Cancellation probability', f'{prob:.1%}')
    r2.metric('Prediction', 'Will cancel' if pred == 1 else 'Will not cancel')

    if prob >= 0.6:
        st.error('High cancellation risk')
    elif prob >= 0.35:
        st.warning('Medium cancellation risk')
    else:
        st.success('Low cancellation risk')

    st.subheader('Recommendations for this booking')
    tips = []
    if prob >= 0.6:
        tips.append('High risk: ask for a deposit or prepayment, and reconfirm the booking about 7 days before arrival.')
        tips.append('Consider a small overbooking buffer for the arrival date, and keep a waiting list ready.')
    elif prob >= 0.35:
        tips.append('Medium risk: send a reminder and a pre-arrival message, and offer a discount for prepaying.')
    else:
        tips.append('Low risk: standard handling. Focus on upselling rooms and services.')
    if deposit_type == 'No Deposit' and lead_time > 90:
        tips.append('Long lead time with no deposit: offer a non-refundable or partial-prepayment rate.')
    if market_segment in ['Online TA', 'Groups']:
        tips.append('Online travel agent and group bookings: use shorter free-cancellation windows and release dates for group blocks.')
    if previous_cancellations > 0:
        tips.append('The guest has cancelled before: contact the guest to confirm the stay.')
    if special_requests == 0 and booking_changes == 0:
        tips.append('No requests or changes so far: a personalised pre-arrival email can increase commitment.')
    for t in tips:
        st.write('- ' + t)

st.header('4. General Recommendations for Reservation Managers')
st.write('- Use the cancellation charts above to set deposit and cancellation rules for the highest-risk segments.')
st.write('- Review high-risk arrival dates one week ahead and adjust overbooking and staffing.')
st.write('- Track model performance regularly and retrain it as new bookings arrive.')
