"""
석유화학 기업 재무 리스크 예측 대시보드
실행 방법: streamlit run 04_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import shap
import warnings
import os

from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score

warnings.filterwarnings("ignore")
matplotlib.rcParams["font.family"] = "Malgun Gothic"
matplotlib.rcParams["axes.unicode_minus"] = False

# ─────────────────────────────────────────────────────
# 페이지 설정
# ─────────────────────────────────────────────────────

st.set_page_config(
    page_title="석유화학 재무 리스크 예측",
    page_icon="⚗️",
    layout="wide",
)

st.title("⚗️ 석유화학 기업 재무 리스크 예측 모델")
st.markdown("**나프타 가격·환율·재무지표 기반 XGBoost 분류 모델** | 산업은행 정책금융 심사 지원 도구")
st.divider()

# ─────────────────────────────────────────────────────
# 데이터 & 모델 로드 (캐시)
# ─────────────────────────────────────────────────────

FEATURES = [
    "부채비율(%)", "유동비율(%)", "영업이익률(%)",
    "이자보상배율", "ROE(%)",
    "나프타가격_USD", "원달러환율", "기준금리(%)",
    "나프타_YoY변동(%)", "나프타원가부담지수",
    "나프타급등여부", "고금리여부", "고환율여부",
]
TARGET = "리스크레이블"
META   = ["기업명", "연도", "그룹"]

@st.cache_data
def load_data():
    df = pd.read_csv("merged_dataset.csv", encoding="utf-8-sig")
    return df

@st.cache_resource
def train_model(df):
    model_df = df[FEATURES + [TARGET] + META].dropna().reset_index(drop=True)
    X = model_df[FEATURES].values
    y = model_df[TARGET].values

    smote = SMOTE(random_state=42, k_neighbors=3)
    X_res, y_res = smote.fit_resample(X, y)

    model = XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        min_child_weight=3, reg_alpha=0.1, reg_lambda=1.0,
        random_state=42, eval_metric="logloss", verbosity=0,
    )
    model.fit(X_res, y_res)
    return model, model_df, X, y

df = load_data()
model, model_df, X, y = train_model(df)

# ─────────────────────────────────────────────────────
# 사이드바 — 기업 선택 & 시나리오 설정
# ─────────────────────────────────────────────────────

st.sidebar.header("🔧 분석 설정")

companies   = sorted(model_df["기업명"].unique())
selected_co = st.sidebar.selectbox("기업 선택", companies)

years     = sorted(model_df["연도"].unique())
sel_year  = st.sidebar.selectbox("기준 연도", years, index=len(years)-1)

st.sidebar.divider()
st.sidebar.subheader("📈 시나리오 설정")
naphtha_chg = st.sidebar.slider("나프타 가격 변동률 (%)", -30, 80, 0, step=5)
fx_chg      = st.sidebar.slider("원달러 환율 변동률 (%)", -10, 30, 0, step=5)
rate_chg    = st.sidebar.slider("기준금리 변동 (%p)",    -1.0, 2.0, 0.0, step=0.25)

# ─────────────────────────────────────────────────────
# 탭 구성
# ─────────────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs(
    ["🏢 기업 리스크 분석", "📊 전체 현황", "🔮 시나리오 분석", "🧠 SHAP 해석"]
)


# ════════════════════════════════════════════════════
# TAB 1: 기업 리스크 분석
# ════════════════════════════════════════════════════

with tab1:
    st.subheader(f"📋 {selected_co} — {sel_year}년 재무 리스크 분석")

    row = model_df[
        (model_df["기업명"] == selected_co) &
        (model_df["연도"]   == sel_year)
    ]

    if row.empty:
        st.warning("해당 기업·연도 데이터가 없습니다.")
    else:
        row = row.iloc[0]
        X_row = np.array([row[FEATURES].values], dtype=float)
        prob  = model.predict_proba(X_row)[0][1]

        # ── 리스크 점수 게이지 ──
        col1, col2, col3 = st.columns([1, 1, 1])

        with col1:
            if prob >= 0.7:
                st.error(f"### 🔴 위험\n**리스크 점수: {prob:.1%}**")
            elif prob >= 0.4:
                st.warning(f"### 🟡 주의\n**리스크 점수: {prob:.1%}**")
            else:
                st.success(f"### 🟢 안전\n**리스크 점수: {prob:.1%}**")

        with col2:
            st.metric("부채비율",     f"{row['부채비율(%)']:.1f}%",
                      delta="위험" if row['부채비율(%)'] > 200 else "정상")
            st.metric("이자보상배율", f"{row['이자보상배율']:.2f}배",
                      delta="위험" if row['이자보상배율'] < 1.0 else "정상")

        with col3:
            st.metric("영업이익률",   f"{row['영업이익률(%)']:.1f}%",
                      delta="위험" if row['영업이익률(%)'] < -5 else "정상")
            st.metric("유동비율",     f"{row['유동비율(%)']:.1f}%",
                      delta="정상" if row['유동비율(%)'] > 100 else "위험")

        st.divider()

        # ── 연도별 리스크 추이 ──
        st.markdown("#### 📅 연도별 리스크 점수 추이")
        co_data = model_df[model_df["기업명"] == selected_co].sort_values("연도")

        probs_trend = []
        for _, r in co_data.iterrows():
            xr   = np.array([r[FEATURES].values], dtype=float)
            prob_r = model.predict_proba(xr)[0][1]
            probs_trend.append({"연도": r["연도"], "리스크점수": prob_r})

        trend_df = pd.DataFrame(probs_trend)

        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(trend_df["연도"], trend_df["리스크점수"],
                marker="o", linewidth=2.5, color="#1565C0")
        ax.axhline(0.7, color="red",    linestyle="--", linewidth=1, label="위험 기준 (0.7)")
        ax.axhline(0.4, color="orange", linestyle="--", linewidth=1, label="주의 기준 (0.4)")
        ax.fill_between(trend_df["연도"], trend_df["리스크점수"], alpha=0.1, color="#1565C0")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("리스크 점수")
        ax.set_title(f"{selected_co} 연도별 리스크 점수")
        ax.legend(fontsize=9)
        ax.set_xticks(trend_df["연도"])
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # ── 주요 재무지표 테이블 ──
        st.markdown("#### 📊 주요 재무지표")
        display_cols = ["연도", "부채비율(%)", "유동비율(%)",
                        "영업이익률(%)", "이자보상배율", "ROE(%)"]
        st.dataframe(
            co_data[display_cols].set_index("연도").style.format("{:.1f}"),
            use_container_width=True
        )


# ════════════════════════════════════════════════════
# TAB 2: 전체 현황
# ════════════════════════════════════════════════════

with tab2:
    st.subheader("📊 2023년 전체 기업 리스크 현황")

    data_2023 = model_df[model_df["연도"] == 2023].copy().reset_index(drop=True)
    X_2023    = data_2023[FEATURES].values
    probs_all = model.predict_proba(X_2023)[:, 1]

    data_2023["리스크점수"] = probs_all.round(3)
    data_2023["리스크등급"] = data_2023["리스크점수"].apply(
        lambda p: "🔴 위험" if p >= 0.7 else ("🟡 주의" if p >= 0.4 else "🟢 안전")
    )

    # 요약 지표
    c1, c2, c3 = st.columns(3)
    c1.metric("전체 기업 수",   f"{len(data_2023)}개")
    c2.metric("위험 기업 수",   f"{(probs_all >= 0.7).sum()}개")
    c3.metric("평균 리스크 점수", f"{probs_all.mean():.1%}")

    # 리스크 점수 막대차트
    sorted_df = data_2023.sort_values("리스크점수", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#E53935" if p >= 0.7 else "#FFA726" if p >= 0.4 else "#43A047"
              for p in sorted_df["리스크점수"]]
    ax.barh(sorted_df["기업명"], sorted_df["리스크점수"], color=colors)
    ax.axvline(0.7, color="red",    linestyle="--", linewidth=1, label="위험(0.7)")
    ax.axvline(0.4, color="orange", linestyle="--", linewidth=1, label="주의(0.4)")
    ax.set_xlabel("리스크 점수")
    ax.set_title("2023년 기업별 리스크 점수")
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1.05)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # 상세 테이블
    st.markdown("#### 상세 데이터")
    show_cols = ["기업명", "그룹", "부채비율(%)", "영업이익률(%)",
                 "이자보상배율", "리스크점수", "리스크등급"]
    st.dataframe(
        data_2023[show_cols].sort_values("리스크점수", ascending=False),
        use_container_width=True, hide_index=True
    )


# ════════════════════════════════════════════════════
# TAB 3: 시나리오 분석
# ════════════════════════════════════════════════════

with tab3:
    st.subheader("🔮 거시경제 시나리오 분석")
    st.markdown(f"나프타 **{naphtha_chg:+d}%** | 환율 **{fx_chg:+d}%** | 금리 **{rate_chg:+.2f}%p** 변화 시 리스크 예측")

    data_s = model_df[model_df["연도"] == 2023].copy().reset_index(drop=True)
    X_s    = data_s[FEATURES].values.copy()

    # 시나리오 적용
    naphtha_idx = FEATURES.index("나프타가격_USD")
    fx_idx      = FEATURES.index("원달러환율")
    rate_idx    = FEATURES.index("기준금리(%)")
    yoy_idx     = FEATURES.index("나프타_YoY변동(%)")

    X_s[:, naphtha_idx] *= (1 + naphtha_chg / 100)
    X_s[:, fx_idx]      *= (1 + fx_chg / 100)
    X_s[:, rate_idx]    += rate_chg
    X_s[:, yoy_idx]      = naphtha_chg  # YoY 변동률 업데이트

    probs_base = model.predict_proba(data_s[FEATURES].values)[:, 1]
    probs_scen = model.predict_proba(X_s)[:, 1]

    data_s["기준점수"]    = probs_base.round(3)
    data_s["시나리오점수"] = probs_scen.round(3)
    data_s["변화"]        = (probs_scen - probs_base).round(3)
    data_s["시나리오등급"] = data_s["시나리오점수"].apply(
        lambda p: "🔴 위험" if p >= 0.7 else ("🟡 주의" if p >= 0.4 else "🟢 안전")
    )

    # 요약
    c1, c2, c3 = st.columns(3)
    c1.metric("현재 위험 기업",   f"{(probs_base >= 0.7).sum()}개")
    c2.metric("시나리오 위험 기업", f"{(probs_scen >= 0.7).sum()}개",
              delta=f"{int((probs_scen>=0.7).sum()) - int((probs_base>=0.7).sum())}개")
    c3.metric("평균 리스크 변화",
              f"{probs_scen.mean():.1%}",
              delta=f"{(probs_scen.mean()-probs_base.mean()):.1%}")

    # 비교 차트
    fig, ax = plt.subplots(figsize=(9, 5))
    x_pos = np.arange(len(data_s))
    width = 0.35
    ax.bar(x_pos - width/2, data_s["기준점수"],   width, label="현재",    color="#90CAF9", alpha=0.9)
    ax.bar(x_pos + width/2, data_s["시나리오점수"], width, label="시나리오", color="#EF9A9A", alpha=0.9)
    ax.axhline(0.7, color="red",    linestyle="--", linewidth=1)
    ax.axhline(0.4, color="orange", linestyle="--", linewidth=1)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(data_s["기업명"], rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("리스크 점수")
    ax.set_title("현재 vs 시나리오 리스크 점수 비교")
    ax.legend()
    ax.set_ylim(0, 1.1)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.dataframe(
        data_s[["기업명", "그룹", "기준점수", "시나리오점수", "변화", "시나리오등급"]]
        .sort_values("시나리오점수", ascending=False),
        use_container_width=True, hide_index=True
    )


# ════════════════════════════════════════════════════
# TAB 4: SHAP 해석
# ════════════════════════════════════════════════════

with tab4:
    st.subheader("🧠 SHAP 변수 중요도 분석")
    st.markdown("**어떤 변수가 리스크 예측에 가장 크게 영향을 미치는가?**")

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 전체 변수 중요도")
        fig, ax = plt.subplots(figsize=(6, 5))
        shap.summary_plot(shap_values, X, feature_names=FEATURES,
                          plot_type="bar", show=False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown("#### 변수값 방향성 (Beeswarm)")
        fig, ax = plt.subplots(figsize=(6, 5))
        shap.summary_plot(shap_values, X, feature_names=FEATURES, show=False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # 선택 기업 SHAP 개별 분석
    st.divider()
    st.markdown(f"#### {selected_co} 개별 SHAP 분석")

    row_sel = model_df[
        (model_df["기업명"] == selected_co) &
        (model_df["연도"]   == sel_year)
    ]
    if not row_sel.empty:
        X_sel        = np.array([row_sel.iloc[0][FEATURES].values], dtype=float)
        shap_val_sel = explainer.shap_values(X_sel)[0]

        shap_df = pd.DataFrame({
            "변수":     FEATURES,
            "SHAP값":   shap_val_sel,
            "실제값":   X_sel[0],
        }).sort_values("SHAP값", key=abs, ascending=False)

        fig, ax = plt.subplots(figsize=(7, 4))
        colors = ["#E53935" if v > 0 else "#1565C0" for v in shap_df["SHAP값"]]
        ax.barh(shap_df["변수"], shap_df["SHAP값"], color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"{selected_co} {sel_year}년 — 변수별 리스크 기여도")
        ax.set_xlabel("SHAP 값 (양수=위험 증가, 음수=위험 감소)")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.dataframe(shap_df.style.format({"SHAP값": "{:.4f}", "실제값": "{:.2f}"}),
                     use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────
# 푸터
# ─────────────────────────────────────────────────────

st.divider()
st.caption("석유화학 기업 재무 리스크 예측 모델 | DART 공시 데이터 + 나프타·환율·금리 기반 | XGBoost + SHAP")