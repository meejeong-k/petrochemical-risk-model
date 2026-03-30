"""
나프타·환율·금리 수집 및 DART 데이터 병합
- 나프타: yfinance 브렌트유 × 0.85
- 환율·금리: 한국은행 ECOS API (공식)
"""

import requests
import pandas as pd
import yfinance as yf

BOK_API_KEY = "4AFVDKB28TZL5L26CO8A"   # ← 발급받은 키 입력

START = "2019-01-01"
END   = "2023-12-31"


# ─────────────────────────────────────────────────────
# 한국은행 ECOS API 호출 함수 (수정)
# ─────────────────────────────────────────────────────

def get_bok(stat_code, item_code, start="201901", end="202312", freq="MM"):
    """
    한국은행 ECOS API — URL 형식 수정
    기존 오류 원인: 응답이 비어서 '연도' 컬럼 생성 실패
    수정: 응답 확인 후 안전하게 파싱
    """
    url = (
        f"https://ecos.bok.or.kr/api/StatisticSearch"
        f"/{BOK_API_KEY}/json/kr/1/200"
        f"/{stat_code}/{freq}/{start}/{end}/{item_code}"
    )

    try:
        res = requests.get(url, timeout=10)
        data = res.json()
    except Exception as e:
        print(f"  ❌ 요청 실패: {e}")
        return pd.DataFrame()

    # 응답 상태 확인
    if "StatisticSearch" not in data:
        err = data.get("RESULT", {})
        print(f"  ❌ ECOS 오류: {err.get('MESSAGE', '알 수 없는 오류')}")
        print(f"     stat_code={stat_code}, item_code={item_code}")
        print(f"     → API 키 확인: {BOK_API_KEY[:8]}...")
        return pd.DataFrame()

    rows = data["StatisticSearch"].get("row", [])
    if not rows:
        print(f"  ⚠ 데이터 없음 (stat_code={stat_code})")
        return pd.DataFrame()

    df = pd.DataFrame(rows)[["TIME", "DATA_VALUE"]]
    df["DATA_VALUE"] = pd.to_numeric(df["DATA_VALUE"], errors="coerce")
    df["연도"] = df["TIME"].str[:4].astype(int)
    return df


# ─────────────────────────────────────────────────────
# STEP 1. API 키 연결 테스트
# ─────────────────────────────────────────────────────

print("STEP 1. ECOS API 연결 테스트...")
test = get_bok("731Y001", "0000001", start="202301", end="202312")
if test.empty:
    print("\n  ⛔ API 키 문제입니다. 아래를 확인하세요:")
    print("  1. https://ecos.bok.or.kr 로그인")
    print("  2. 마이페이지 → 개발자서비스 → API 키 확인")
    print("  3. 키를 BOK_API_KEY 변수에 정확히 붙여넣기")
    print("  4. 신청 후 승인까지 1~2일 걸릴 수 있음\n")
else:
    print("  ✅ ECOS API 연결 성공!")


# ─────────────────────────────────────────────────────
# STEP 2. 나프타 가격 (yfinance)
# ─────────────────────────────────────────────────────

print("\nSTEP 2. 나프타 가격 수집 중 (브렌트유 기준)...")
brent = yf.download("BZ=F", start=START, end=END, interval="1mo", auto_adjust=True)
brent = brent[["Close"]].reset_index()
brent.columns = ["날짜", "브렌트유_USD"]
brent["연도"] = pd.to_datetime(brent["날짜"]).dt.year
brent["나프타가격_USD"] = (brent["브렌트유_USD"] * 0.85).round(2)

naphtha_annual = (
    brent.groupby("연도")[["브렌트유_USD", "나프타가격_USD"]]
    .mean().round(2).reset_index()
)
print(naphtha_annual.to_string(index=False))


# ─────────────────────────────────────────────────────
# STEP 3. 원달러 환율 (ECOS 공식)
# stat_code 731Y001: 주요국 통화의 대원화 환율
# item_code 0000001: 미국 달러
# ─────────────────────────────────────────────────────

print("\nSTEP 3. 원달러 환율 수집 중 (한국은행 ECOS)...")
fx_raw = get_bok("731Y001", "0000001")

if not fx_raw.empty:
    fx_annual = fx_raw.groupby("연도")["DATA_VALUE"].mean().round(1).reset_index()
    fx_annual.columns = ["연도", "원달러환율"]
    print(fx_annual.to_string(index=False))
else:
    # ECOS 실패 시 yfinance 대체
    print("  → yfinance KRW=X 로 대체 수집...")
    fx = yf.download("KRW=X", start=START, end=END, interval="1mo", auto_adjust=True)
    fx = fx[["Close"]].reset_index()
    fx.columns = ["날짜", "원달러환율"]
    fx["연도"] = pd.to_datetime(fx["날짜"]).dt.year
    fx_annual = fx.groupby("연도")["원달러환율"].mean().round(1).reset_index()
    print(fx_annual.to_string(index=False))


# ─────────────────────────────────────────────────────
# STEP 4. 기준금리 (ECOS 공식)
# stat_code 722Y001: 한국은행 기준금리
# item_code 0101000: 기준금리
# ─────────────────────────────────────────────────────

print("\nSTEP 4. 기준금리 수집 중 (한국은행 ECOS)...")
rate_raw = get_bok("722Y001", "0101000")

if not rate_raw.empty:
    rate_annual = rate_raw.groupby("연도")["DATA_VALUE"].last().reset_index()
    rate_annual.columns = ["연도", "기준금리(%)"]
    print(rate_annual.to_string(index=False))
else:
    # ECOS 실패 시 수동 입력 대체
    print("  → 한국은행 공시 기준 수동 입력으로 대체...")
    rate_annual = pd.DataFrame({
        "연도":      [2019, 2020, 2021, 2022, 2023],
        "기준금리(%)": [1.25, 0.50, 1.00, 3.25, 3.50],
    })
    print(rate_annual.to_string(index=False))


# ─────────────────────────────────────────────────────
# STEP 5. 거시경제 데이터 통합
# ─────────────────────────────────────────────────────

print("\nSTEP 5. 거시경제 데이터 통합...")
macro = naphtha_annual.merge(fx_annual, on="연도", how="left")
macro = macro.merge(rate_annual, on="연도", how="left")

macro["나프타가격_KRW"]    = (macro["나프타가격_USD"] * macro["원달러환율"]).round(0)
macro["나프타_YoY변동(%)"] = macro["나프타가격_USD"].pct_change().mul(100).round(1)
macro["나프타급등여부"]     = (macro["나프타_YoY변동(%)"] > 20).astype(int)
macro["고금리여부"]         = (macro["기준금리(%)"] > 2.5).astype(int)
macro["고환율여부"]         = (macro["원달러환율"] > 1300).astype(int)

print("\n[ 거시경제 데이터 최종 ]")
print(macro[["연도", "나프타가격_USD", "나프타가격_KRW",
             "원달러환율", "기준금리(%)", "나프타_YoY변동(%)"]].to_string(index=False))


# ─────────────────────────────────────────────────────
# STEP 6. DART 재무 데이터와 병합
# ─────────────────────────────────────────────────────

print("\nSTEP 6. DART 데이터와 병합...")
dart = pd.read_csv("dart_financial_all.csv", encoding="utf-8-sig")
merged = dart.merge(macro, on="연도", how="left")

merged["나프타원가부담지수"] = (
    merged["나프타가격_KRW"] / (merged["매출액"] / 1e9).replace(0, float("nan"))
).round(4)

merged.to_csv("merged_dataset.csv", index=False, encoding="utf-8-sig")
macro.to_csv("macro_data.csv",      index=False, encoding="utf-8-sig")

print(f"\n✅ 병합 완료: {merged.shape[0]}행 × {merged.shape[1]}열")
print("저장: merged_dataset.csv / macro_data.csv")

print("\n[ 연도별 나프타 가격 & 위험 기업 분포 ]")
summary = merged.groupby("연도").agg(
    나프타가격_USD=("나프타가격_USD", "first"),
    원달러환율=("원달러환율", "first"),
    위험기업수=("리스크레이블", "sum"),
    전체기업수=("리스크레이블", "count"),
).reset_index()
summary["위험비율(%)"] = (summary["위험기업수"] / summary["전체기업수"] * 100).round(1)
print(summary.to_string(index=False))

"""
지금까지 완성된 것
dart_financial_all.csv   ← DART 재무 데이터 (18개 기업 × 5년)
macro_data.csv           ← 나프타·환율·금리 거시경제 데이터
merged_dataset.csv       ← 최종 병합 데이터 (90행 × 29열) ← 모델링 준비 완료!
"""