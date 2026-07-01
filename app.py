import streamlit as st
import pandas as pd
import numpy as np
import joblib


kmeans=joblib.load('kmeans_model.pkl')
scaler=joblib.load('scaler.pkl')

st.title('Customer Segmntation App')
st.write('Enter customer details to predict segment')

age=st.number_input('Age',min_value=18,max_value=100,value=35)
income=st.number_input('Income',min_value=1000,max_value=200000,value=10000)
total_spending=st.number_input('Toatal Spending',min_value=0,max_value=5000,value=100)
num_web_purchases=st.number_input('Number of web purchases',min_value=0,max_value=30,value=15)
num_store_purchases=st.number_input('Number of store purchases',min_value=0,max_value=30,value=5)
num_web_visits=st.number_input('Number of web visits',min_value=0,max_value=30,value=5)
recency=st.number_input('Recency',min_value=0,max_value=120,value=50)


input_data=pd.DataFrame({
    'Age':[age],
    'Income':[income],
    'Total_spending':[total_spending],
    'NumWebPurchases':[num_web_purchases],
    'NumStorePurchases':[num_store_purchases],
    'NumWebVisitsMonth':[num_web_visits],
    'Recency':[recency]
})

input_scaled=scaler.transform(input_data)

if st.button('Predict Segment'):
    cluster=kmeans.predict(input_scaled)
    st.success(f"Predicted Segment: Cluster {cluster}")



































