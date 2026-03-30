"""
최종 완성 코드 v6 — 진짜 마지막
수정: 영업이익 계정명 ifrs-full_OperatingProfit → dart_OperatingIncomeLoss
      (LG화학·효성화학·대한유화 실데이터로 확인 완료)
API_KEY만 입력하고 바로 실행하세요.
"""

import requests
import pandas as pd
import time

API_KEY = "b05230214b6f113d77f07eec8d28a2c630cb6452"

COMPANIES = {
    "LG화학":       "00356361",
    "롯데케미칼":    "00165413",
    "한화솔루션":    "00162461",
    "SK이노베이션":  "00631518",
    "금호석유화학":  "00106368",
    "대한유화":      "00260383",
    "한솔케미칼":    "00140955",
    "효성화학":      "01316236",
    "OCI홀딩스":    "00148896",
    "동성화인텍":    "00231105",
    "SKC":          "00139889",
    "코오롱인더":    "00795135",
    "티케이지휴켐스": "00426086",
    "한국카본":      "00159795",
    "케이씨씨":      "00105271",
    "롯데정밀화학":  "00157681",
    "이수화학":      "00145552",
    "애경케미칼":    "00936787",
}

GROUP_MAP = {
    "LG화학": "대형종합", "롯데케미칼": "대형종합", "한화솔루션": "대형종합",
    "SK이노베이션": "대형종합", "금호석유화학": "대형종합",
    "대한유화": "중견석유화학", "한솔케미칼": "중견석유화학", "효성화학": "중견석유화학",
    "OCI홀딩스": "중견석유화학", "동성화인텍": "중견석유화학",
    "SKC": "다운스트림", "코오롱인더": "다운스트림", "티케이지휴켐스": "다운스트림",
    "한국카본": "다운스트림", "케이씨씨": "다운스트림",
    "롯데정밀화학": "리스크높음", "이수화학": "리스크높음", "애경케미칼": "리스크높음",
}

YEARS = [2019, 2020, 2021, 2022, 2023]

ITEMS = {
    "ifrs-full_Revenue":            "매출액",
    "dart_OperatingIncomeLoss":     "영업이익",    # ✅ 수정
    "ifrs-full_Assets":             "자산총계",
    "ifrs-full_Liabilities":        "부채총계",
    "ifrs-full_Equity":             "자본총계",
    "ifrs-full_CurrentAssets":      "유동자산",
    "ifrs-full_CurrentLiabilities": "유동부채",
    "ifrs-full_FinanceCosts":       "이자비용",    # ✅ 확인 완료
    "ifrs-full_ProfitLoss":         "당기순이익",
}


def parse_amount(val):
    try:
        cleaned = str(val).replace(",", "").strip()
        return int(cleaned) if cleaned and cleaned != "nan" else 0
    except:
        return 0


def fetch_one(corp_code, year):
    url = "https://opendart.fss.or.kr/api/fnlttSinglAcntAll.json"
    params = {
        "crtfc_key":  API_KEY,
        "corp_code":  corp_code,
        "bsns_year":  str(year),
        "reprt_code": "11011",
        "fs_div":     "CFS",
    }
    res = requests.get(url, params=params).json()
    if res["status"] != "000":
        return None
    return pd.DataFrame(res["list"])


def collect_all():
    all_rows = []
    total = len(COMPANIES) * len(YEARS)
    count = 0
    no_data = []

    for company, corp_code in COMPANIES.items():
        for year in YEARS:
            count += 1
            print(f"[{count:>3}/{total}] {company} {year}년 수집 중...")

            df = fetch_one(corp_code, year)
            row = {"기업명": company, "연도": year, "그룹": GROUP_MAP.get(company, "기타")}

            if df is not None:
                for acct_id, korean in ITEMS.items():
                    match = df[df["account_id"] == acct_id]
                    row[korean] = parse_amount(match.iloc[0]["thstrm_amount"]) if not match.empty else 0
            else:
                print(f"     ⚠ 데이터 없음")
                no_data.append(f"{company} {year}년")
                for korean in ITEMS.values():
                    row[korean] = None

            all_rows.append(row)
            time.sleep(0.3)

    result = pd.DataFrame(all_rows)

    eq = result["자본총계"].replace(0, float("nan"))
    cl = result["유동부채"].replace(0, float("nan"))
    rv = result["매출액"].replace(0, float("nan"))
    ic = result["이자비용"].replace(0, float("nan"))

    result["부채비율(%)"]   = (result["부채총계"] / eq * 100).round(1)
    result["유동비율(%)"]   = (result["유동자산"] / cl * 100).round(1)
    result["영업이익률(%)"] = (result["영업이익"] / rv * 100).round(1)
    result["이자보상배율"]  = (result["영업이익"] / ic).round(2)
    result["ROE(%)"]       = (result["당기순이익"] / eq * 100).round(1)

    cond_a = result["부채비율(%)"] > 200
    cond_b = result["이자보상배율"] < 1.0
    cond_c = result["영업이익률(%)"] < -5.0

    result["리스크레이블"] = (cond_a | cond_b | cond_c).astype(int)

    result["위험사유"] = ""
    result.loc[cond_a, "위험사유"] += "고부채 "
    result.loc[cond_b, "위험사유"] += "이자미달 "
    result.loc[cond_c, "위험사유"] += "영업적자 "
    result["위험사유"] = result["위험사유"].str.strip()

    result.to_csv("dart_financial_all.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 55)
    print("✅ 데이터 수집 완료!")
    print("=" * 55)
    print(f"총 데이터: {len(result)}개")
    print(f"저장 파일: dart_financial_all.csv")

    print("\n[ 리스크 레이블 분포 ]")
    print(result["리스크레이블"].value_counts().rename({0: "안전(0)", 1: "위험(1)"}).to_string())

    print("\n[ 영업이익 정상 수집 확인 — LG화학 5개년 ]")
    lg = result[result["기업명"] == "LG화학"][
        ["연도", "매출액", "영업이익", "이자비용", "영업이익률(%)", "이자보상배율"]
    ]
    print(lg.to_string(index=False))

    print("\n[ 위험(1)으로 분류된 데이터 ]")
    danger = result[result["리스크레이블"] == 1][
        ["기업명", "연도", "부채비율(%)", "이자보상배율", "영업이익률(%)", "위험사유"]
    ]
    print(danger.to_string(index=False))

    if no_data:
        print("\n[ ⚠ 데이터 없는 항목 ]")
        for item in no_data:
            print(f"  - {item}")
    else:
        print("\n데이터 누락 없음 ✅")

    return result


if __name__ == "__main__":
    print(f"수집 대상: {len(COMPANIES)}개 기업 × {len(YEARS)}개 연도 = {len(COMPANIES)*len(YEARS)}개\n")
    final_df = collect_all()


"""
지금까지 수집한거 정리
dart_financial_all.csv
├── 18개 기업 × 5개 연도 = 90개 데이터
├── 매출액, 영업이익, 부채총계 등 9개 원본 지표
├── 부채비율, 유동비율, 영업이익률, 이자보상배율, ROE 5개 파생 지표
└── 리스크레이블 (안전 65 / 위험 25), 위험사유
"""