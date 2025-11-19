#######################
# Import libraries
import streamlit as st
import pandas as pd
import altair as alt
import plotly.express as px

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, accuracy_score

#######################
# Page configuration
st.set_page_config(
    page_title="KOSPI & FX Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded")

alt.themes.enable("default")

#######################
# CSS styling
st.markdown("""
<style>

[data-testid="block-container"] {
    padding-left: 2rem;
    padding-right: 2rem;
    padding-top: 1rem;
    padding-bottom: 0rem;
    margin-bottom: -7rem;
}

[data-testid="stVerticalBlock"] {
    padding-left: 0rem;
    padding-right: 0rem;
}

[data-testid="stMetric"] {
    background-color: #393939;
    text-align: center;
    padding: 15px 0;
}

[data-testid="stMetricLabel"] {
  display: flex;
  justify-content: center;
  align-items: center;
}

[data-testid="stMetricDeltaIcon-Up"] {
    position: relative;
    left: 38%;
    transform: translateX(-50%);
}

[data-testid="stMetricDeltaIcon-Down"] {
    position: relative;
    left: 38%;
    transform: translateX(-50%);
}

</style>
""", unsafe_allow_html=True)

#######################
# Load data
df = pd.read_csv('코스피환율.csv')
df['날짜'] = pd.to_datetime(df['날짜'])

# 숫자 변환
df['가격'] = df['가격'].astype(str).str.replace(",", "").astype(float)
df['환율'] = df['환율'].astype(str).str.replace(",", "").astype(float)
df['변화율_n'] = df['변화율'].str.replace("%", "").astype(float)
df['거래량_n'] = df['거래량'].str.replace("M", "").astype(float)

#######################
# Sidebar
with st.sidebar:
    st.title("🔎 머신러닝 분석")

    ml_method = st.selectbox(
        "분석할 기법 선택",
        ["회귀 (Regression)", "분류 (Classification)", "군집 (Clustering)"]
    )

    st.markdown("— 데이터 필터 —")
    selected_year = st.selectbox(
        "연도 선택",
        sorted(df['날짜'].dt.year.unique(), reverse=True)
    )

#######################
# Filter data
df_year = df[df['날짜'].dt.year == selected_year]

#######################
# Layout
col = st.columns((1.5, 4.5, 2), gap='medium')

########################################
# Column 0 — KPI
########################################
with col[0]:
    st.subheader("📌 요약 지표")

    st.metric("📈 코스피 평균", f"{df_year['가격'].mean():,.2f}")
    st.metric("💱 환율 평균", f"{df_year['환율'].mean():,.2f}")
    st.metric("📉 평균 변화율 (%)", f"{df_year['변화율_n'].mean():.2f}")

########################################
# Column 1 — Visualization
########################################
with col[1]:
    st.subheader("📊 가격 / 환율 시각화")

    fig = px.line(df_year, x='날짜', y=['가격', '환율'], markers=True)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📉 변화율 추이")
    fig2 = px.line(df_year, x='날짜', y='변화율_n')
    st.plotly_chart(fig2, use_container_width=True)

########################################
# Column 2 — Machine Learning
########################################
with col[2]:
    st.subheader("🤖 머신러닝 결과")

    ###################################
    # 1) 회귀 (Regression)
    ###################################
    if ml_method == "회귀 (Regression)":

        st.write("📘 **다음날 코스피 가격 예측 (Linear Regression)**")

        df_reg = df.copy()
        df_reg['다음날가격'] = df_reg['가격'].shift(-1)
        df_reg = df_reg.dropna()

        X = df_reg[['가격', '환율', '변화율_n', '거래량_n']]
        y = df_reg['다음날가격']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )

        model = LinearRegression()
        model.fit(X_train, y_train)

        pred = model.predict(X_test)
        mse = mean_squared_error(y_test, pred)

        st.metric("MSE (오차)", f"{mse:.2f}")

        st.subheader("📉 실제값 vs 예측값")
        pred_df = pd.DataFrame({
            "실제값": y_test.values,
            "예측값": pred
        })

        st.line_chart(pred_df)

    ###################################
    # 2) 분류 (Classification)
    ###################################
    elif ml_method == "분류 (Classification)":

        st.write("📕 **상승/하락 예측 (RandomForest)**")

        df_clf = df.copy()
        df_clf['상승'] = (df_clf['변화율_n'] > 0).astype(int)

        X = df_clf[['가격', '환율', '거래량_n']]
        y = df_clf['상승']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )

        clf = RandomForestClassifier()
        clf.fit(X_train, y_train)
        pred = clf.predict(X_test)

        acc = accuracy_score(y_test, pred)

        st.metric("정확도", f"{acc*100:.2f}%")

        result_df = pd.DataFrame({
            "날짜": df_clf.iloc[y_test.index]['날짜'].values,
            "실제(상승=1)": y_test.values,
            "예측": pred
        })

        st.subheader("예측 결과 (날짜 포함)")
        st.write(result_df.head(20))

    ###################################
    # 3) 군집 (Clustering)
    ###################################
    elif ml_method == "군집 (Clustering)":

        st.write("📙 **시장 상태 3개 군집 분석 (KMeans)**")

        df_clust = df.copy()
        features = df_clust[['가격', '환율', '변화율_n', '거래량_n']]

        scaler = StandardScaler()
        scaled = scaler.fit_transform(features)

        kmeans = KMeans(n_clusters=3, random_state=42)
        df_clust['클러스터'] = kmeans.fit_predict(scaled)

        st.subheader("📌 클러스터 샘플")
        st.dataframe(df_clust[['날짜', '가격', '환율', '변화율_n', '클러스터']].head())

        st.subheader("📊 날짜별 클러스터 변화")
        fig3 = px.scatter(df_clust, x='날짜', y='가격', color='클러스터')
        st.plotly_chart(fig3, use_container_width=True)
