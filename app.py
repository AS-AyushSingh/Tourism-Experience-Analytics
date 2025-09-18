import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load preprocessed data and models (assumes notebook variables are saved as files)
# You may need to adjust paths and saving/loading logic as per your workflow
merged = pd.read_pickle('merged.pkl')
scaler_clf = joblib.load('scaler_clf.pkl')
scaler_reg = joblib.load('scaler_reg.pkl')
clf_model = joblib.load('clf_model.pkl')
reg_model = joblib.load('reg_model.pkl')

st.title('Tourism Experience Analytics')
st.sidebar.header('User Input')

def user_input_features():
    continent = st.sidebar.selectbox('Continent', merged['ContinentId'].unique())
    region = st.sidebar.selectbox('Region', merged['RegionId'].unique())
    country = st.sidebar.selectbox('Country', merged['CountryId_x'].unique())
    city = st.sidebar.selectbox('City', merged['CityId'].unique())
    visit_year = st.sidebar.slider('Visit Year', int(merged['VisitYear'].min()), int(merged['VisitYear'].max()), int(merged['VisitYear'].min()))
    visit_month = st.sidebar.slider('Visit Month', 1, 12, 1)
    attraction_type = st.sidebar.selectbox('Attraction Type', merged['AttractionTypeId'].unique())
    return pd.DataFrame({
        'ContinentId': [continent],
        'RegionId': [region],
        'CountryId_x': [country],
        'CityId': [city],
        'VisitYear': [visit_year],
        'VisitMonth': [visit_month],
        'AttractionTypeId': [attraction_type]
    })

input_df = user_input_features()

if st.button('Predict Visit Mode'):
    input_scaled = scaler_clf.transform(input_df)
    visit_mode_pred = clf_model.predict(input_scaled)
    st.write(f'Predicted Visit Mode: {visit_mode_pred[0]}')

if st.button('Predict Attraction Rating'):
    input_scaled = scaler_reg.transform(input_df)
    rating_pred = reg_model.predict(input_scaled)
    st.write(f'Predicted Attraction Rating: {rating_pred[0]:.2f}')

if st.button('Recommend Attractions'):
    user_id = st.sidebar.selectbox('UserId', merged['UserId'].unique())
    user_attractions = merged[merged['UserId'] == user_id]['AttractionTypeId'].unique()
    similar_attractions = merged[merged['AttractionTypeId'].isin(user_attractions)]['Attraction'].unique()
    st.write('Recommended Attractions:', similar_attractions[:5])

st.subheader('Popular Attraction Types')
st.bar_chart(merged['AttractionTypeId'].value_counts())

st.subheader('Visit Mode Distribution')
st.bar_chart(merged['VisitMode'].value_counts())

st.subheader('Ratings Distribution')
import matplotlib.pyplot as plt
fig, ax = plt.subplots()
ax.hist(merged['Rating'], bins=10, color='skyblue', edgecolor='black')
ax.set_xlabel('Rating')
ax.set_ylabel('Count')
ax.set_title('Ratings Distribution')
st.pyplot(fig)
