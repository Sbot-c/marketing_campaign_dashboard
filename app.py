import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# --- CONFIGURATION ---
st.set_page_config(page_title="Marketing Campaign Analytics", layout="wide", page_icon="🏎️")

# Top Banner (Formula 1 Car)
st.image("https://images.unsplash.com/photo-1532980400857-e8d9d275d858?auto=format&fit=crop&w=2000&q=80", 
         use_container_width=True, caption="Accelerating Marketing Performance")

st.title("📈 Marketing Campaign & Customer Insights")
st.markdown("A comprehensive analysis of customer demographic spending patterns and campaign fatigue.")

# --- DATA LOADING & PROCESSING ---
@st.cache_data
def load_data():
    df = pd.read_excel('Marketing_Campaign.xlsx')
    
    # Data Cleaning
    df['Income'] = df['Income'].fillna(df['Income'].median())
    df.drop(['Z_CostContact', 'Z_Revenue'], axis=1, inplace=True, errors='ignore')
        
    # Feature Engineering
    df['Total_Spent'] = df[['MntWines', 'MntFruits', 'MntMeatProducts', 
                            'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']].sum(axis=1)
    df['Total_Children'] = df['Kidhome'] + df['Teenhome']
    df['Total_Purchases'] = df[['NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases']].sum(axis=1)
    
    # --- FIXED CAMPAIGN SUMMING BLOCK ---
    camp_cols = ['AcceptedCmp1', 'AcceptedCmp2', 'AcceptedCmp3', 'AcceptedCmp4', 'AcceptedCmp5', 'Response']
    
    for col in camp_cols:
        if col in df.columns:
            if df[col].dtype == 'object':
                df[col] = df[col].astype(str).str.strip().str.lower().map(
                    {'yes': 1, 'no': 0, '1': 1, '0': 0, '1.0': 1, '0.0': 0}
                )
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
            
    df['Total_Campaigns_Accepted'] = df[camp_cols].sum(axis=1)
    # ------------------------------------
    
    df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'])
    max_year = df['Dt_Customer'].dt.year.max()
    df['Age'] = max_year - df['Year_Birth']
    
    # Filter out extreme outliers
    df = df[df['Age'] < 90]
    
    return df

df = load_data()

# --- KPI METRICS ---
st.markdown("### 📊 High-Level Metrics")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Customers", f"{len(df):,}")
col2.metric("Average Income", f"${df['Income'].mean():,.2f}")
col3.metric("Average Total Spend", f"${df['Total_Spent'].mean():,.2f}")
col4.metric("Avg Campaigns Accepted", f"{df['Total_Campaigns_Accepted'].mean():,.2f}")

st.markdown("---")

# --- K-MEANS CUSTOMER SEGMENTATION ---
st.markdown("### 🤖 Predictive Customer Segmentation (K-Means)")
st.markdown("Dynamically group customers based on their Income and Total Spend to identify high-value targets.")

# Local controls for K-Means
col_k1, col_k2 = st.columns([1, 3])
with col_k1:
    n_clusters = st.slider("Select Number of Clusters", min_value=2, max_value=6, value=3, key="kmeans_slider")

# Run K-Means
cluster_data = df[['Income', 'Total_Spent']].dropna()
scaler = StandardScaler()
scaled_data = scaler.fit_transform(cluster_data)
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
df['Customer_Segment'] = kmeans.fit_predict(scaled_data)
df['Customer_Segment'] = df['Customer_Segment'].astype(str)

with col_k2:
    fig_cluster = px.scatter(df, x="Income", y="Total_Spent", color="Customer_Segment",
                             title=f"Customer Segments ({n_clusters} Clusters)",
                             hover_data=['Age', 'Education'],
                             color_discrete_sequence=px.colors.qualitative.Bold)
    fig_cluster.update_layout(xaxis_range=[0, 200000])
    st.plotly_chart(fig_cluster, use_container_width=True)

st.markdown("---")

# --- VISUALIZATIONS WITH LOCAL FILTERS ---
colA, colB = st.columns(2)

with colA:
    st.markdown("### Spending Power by Income")
    # Local Filter 1
    edu_filter1 = st.multiselect("Filter by Education", df['Education'].unique(), default=df['Education'].unique(), key='edu1')
    filtered_df1 = df[df['Education'].isin(edu_filter1)]
    
    fig_scatter = px.scatter(filtered_df1, x="Income", y="Total_Spent", color="Total_Campaigns_Accepted", 
                             color_continuous_scale="Viridis")
    fig_scatter.update_layout(xaxis_range=[0, 200000])
    st.plotly_chart(fig_scatter, use_container_width=True)

with colB:
    st.markdown("### Demographics: Age Profile")
    # Local Filter 2
    marital_filter2 = st.multiselect("Filter by Marital Status", df['Marital_Status'].unique(), default=df['Marital_Status'].unique(), key='mar2')
    filtered_df2 = df[df['Marital_Status'].isin(marital_filter2)]
    
    fig_hist = px.histogram(filtered_df2, x="Age", nbins=20, color_discrete_sequence=['#FF4B4B'])
    st.plotly_chart(fig_hist, use_container_width=True)

colC, colD = st.columns(2)

with colC:
    st.markdown("### Revenue Breakdown by Category")
    # Local Filter 3
    kid_filter3 = st.multiselect("Filter by Number of Children", df['Total_Children'].unique(), default=df['Total_Children'].unique(), key='kid3')
    filtered_df3 = df[df['Total_Children'].isin(kid_filter3)]
    
    spend_cols = ['MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']
    spend_sums = filtered_df3[spend_cols].sum().reset_index()
    spend_sums.columns = ['Category', 'Total Amount']
    spend_sums['Category'] = spend_sums['Category'].str.replace('Mnt', '')
    
    fig_pie = px.pie(spend_sums, values='Total Amount', names='Category', hole=0.4,
                     color_discrete_sequence=px.colors.qualitative.Pastel)
    st.plotly_chart(fig_pie, use_container_width=True)

with colD:
    st.markdown("### Campaign Fatigue Analysis")
    # Local Filter 4
    edu_filter4 = st.multiselect("Filter by Education", df['Education'].unique(), default=df['Education'].unique(), key='edu4')
    filtered_df4 = df[df['Education'].isin(edu_filter4)]
    
    camp_cols = ['AcceptedCmp1', 'AcceptedCmp2', 'AcceptedCmp3', 'AcceptedCmp4', 'AcceptedCmp5', 'Response']
    camp_sums = filtered_df4[camp_cols].sum().reset_index()
    camp_sums.columns = ['Campaign', 'Acceptances']
    
    fig_bar = px.bar(camp_sums, x='Campaign', y='Acceptances', text='Acceptances',
                     color='Acceptances', color_continuous_scale="Oryel")
    st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")

# --- CORRELATION HEATMAP ---
st.markdown("### Feature Correlation Matrix")
# Local Filter 5
segment_filter5 = st.multiselect("Filter by Customer Segment", df['Customer_Segment'].unique(), default=df['Customer_Segment'].unique(), key='seg5')
filtered_df5 = df[df['Customer_Segment'].isin(segment_filter5)]

numeric_df = filtered_df5.select_dtypes(include=[np.number])
corr = numeric_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
df_mask = corr.mask(mask)

fig_corr = go.Figure(data=go.Heatmap(
    z=df_mask.values,
    x=df_mask.columns,
    y=df_mask.index,
    colorscale='RdBu',
    zmin=-1, zmax=1,
    hoverongaps=False
))
fig_corr.update_layout(height=800)
st.plotly_chart(fig_corr, use_container_width=True)
