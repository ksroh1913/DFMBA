"""최신 자료로 최종 모델 입력표 다시 만들기 (매월 업데이트용).

  python 3_run/03_build_input.py --team <팀 저장소 폴더>

<팀 저장소 폴더> = 팀 최종 코드(2_team_final-model-v4)를 최신 자료로 돌린 폴더. 거기서 두 가지를 읽는다.
  1) analysis/output/모형입력표_10차_values.csv   ← analysis/model_values.py 결과 (경제변수 47개 + 월세지수 Y)
  2) processed/부동산원_주택시장소비심리지수.csv, processed/부동산원_수급동향_아파트.csv  ← preprocess/prep_rone_sentiment.py · prep_rone_supply_demand.py 결과
만드는 것 (실험 때와 같은 규칙, 1_input/입력표_만든과정.md):
  - 경제변수 47개 중 15개를 뺀 32개 (중복 8 + 자료 품질 7)
  - 심리 지역차 2열 = 시도 값 − 17개 시도 평균, 결정월 s 에는 s−1월 값
출력: 1_input/model_input_latest.csv (model_input_final.csv 와 같은 열·순서, 결정월만 더 김)
검증: 기존 입력표(model_input_final.csv)와 겹치는 행을 비교해 바뀐 값을 알려 준다
      (원자료가 고쳐지면 과거 값도 조금 바뀔 수 있음 → 바뀐 열·달을 화면과 build_check.csv 에 남김)
"""
import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
FINAL = os.path.join(EXP, "1_input", "model_input_final.csv")
LATEST = os.path.join(EXP, "1_input", "model_input_latest.csv")
CHECK = os.path.join(EXP, "1_input", "build_check.csv")

DROP = ("V009", "V015", "V017", "V024", "V007", "V056", "V057", "V059", "V069", "V071", "V035", "V044", "V047", "V049", "V066")
SIDO = ["서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종", "경기", "강원", "충북", "충남", "전북", "전남", "경북", "경남", "제주"]
SENT = (("부동산원_주택시장소비심리지수.csv", None, "SENT_소비심리_지역차"),
        ("부동산원_수급동향_아파트.csv", "매매수급동향_아파트", "SENT_매매수급_지역차"))


def rd(p):
    return pd.read_csv(p, encoding="utf-8-sig")


def sentiment(processed):
    """부동산원 심리·수급 → 시도 − 17개 시도 평균, 결정월 s 에 s−1월 값 (F_v4 01_build_features.py G3 와 같은 계산)"""
    out = []
    for fn, stat, name in SENT:
        d = rd(os.path.join(processed, fn))
        d = d[d["자치구"].isna()]
        if stat:
            d = d[d["통계명"] == stat]
        w = d.pivot_table(index="연월", columns="광역지자체", values="값")
        w.index = pd.PeriodIndex(w.index, freq="M")
        w = w[[s for s in SIDO if s in w]]
        nat = w["전국"] if "전국" in w else w.mean(axis=1)      # 파일에 전국 행이 없어 17개 시도 평균
        g = w.sub(nat, axis=0)
        g.index = g.index + 1                                   # 결정월 = 자료월 + 1
        s = g.stack().rename(name).reset_index()
        s.columns = ["결정월", "region", name]
        s["결정월"] = s["결정월"].astype(str)
        out.append(s.set_index(["region", "결정월"]))
    return pd.concat(out, axis=1).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", required=True, help="팀 최종 코드를 최신 자료로 돌린 폴더 (analysis/output, processed 가 있는 곳)")
    ap.add_argument("--out", default=LATEST)
    a = ap.parse_args()
    team = rd(os.path.join(a.team, "analysis", "output", "모형입력표_10차_values.csv"))
    final = rd(FINAL)
    cols = list(final.columns)
    keep = [c for c in team.columns if not (c[:4] in DROP)]
    sent = sentiment(os.path.join(a.team, "processed"))
    df = team[keep].merge(sent, on=["region", "결정월"], how="left")
    miss = [c for c in cols if c not in df.columns]
    extra = [c for c in df.columns if c not in cols]
    assert not miss and not extra, f"열이 기존 입력표와 다름: 없음 {miss}, 남음 {extra}"
    df = df[cols]
    df["_o"] = df["region"].map({r: i for i, r in enumerate(SIDO)})
    df = df.sort_values(["_o", "결정월"]).drop(columns="_o").reset_index(drop=True)
    df.to_csv(a.out, index=False, encoding="utf-8-sig")

    # 기존 입력표와 비교 (겹치는 행)
    k = ["region", "결정월"]
    m = final.merge(df, on=k, suffixes=("_old", "_new"))
    rows = []
    for c in cols[2:]:
        if c == "구간":
            continue
        o, n = m[c + "_old"], m[c + "_new"]
        both = o.notna() & n.notna()
        d = (o - n).abs().where(both, 0)
        ch = (d > 1e-9) | (o.isna() != n.isna())
        if ch.any():
            months = sorted(m.loc[ch, "결정월"].unique())
            rows.append({"열": c, "바뀐 행": int(ch.sum()), "최대 차이": float(d.max()),
                         "빈칸→값": int((o.isna() & n.notna()).sum()), "값→빈칸": int((o.notna() & n.isna()).sum()),
                         "첫 달": months[0], "끝 달": months[-1]})
    R = pd.DataFrame(rows, columns=["열", "바뀐 행", "최대 차이", "빈칸→값", "값→빈칸", "첫 달", "끝 달"])
    R.to_csv(CHECK, index=False, encoding="utf-8-sig")
    last = df.loc[df[cols[11:]].notna().any(axis=1), "결정월"].max()
    print(f"저장: {os.path.relpath(a.out, EXP)}  {df.shape[0]}행 × {df.shape[1]}열, 결정월 {df['결정월'].min()} ~ {df['결정월'].max()}")
    print(f"기존 입력표와 겹치는 행 {len(m)}개 중 값이 바뀐 열 {len(R)}개 (자세히: 1_input/build_check.csv)")
    if len(R):
        pd.set_option("display.width", 200)
        print(R.to_string(index=False))
    # 가장 최근 결정월의 빈칸
    t = df["결정월"].max()
    q = df[df["결정월"] == t]
    blank = q[cols[11:]].isna().mean()
    print(f"\n가장 최근 결정월 {t}: R_last 있음 {int(q['R_last'].notna().sum())}/17, 경제변수 빈칸 비율 평균 {blank.mean():.0%}")
    if (blank > 0).any():
        print("  빈칸 있는 열(모델은 학습창 중앙값으로 채움):", ", ".join(f"{c.split('_')[0]} {v:.0%}" for c, v in blank[blank > 0].items()))


if __name__ == "__main__":
    main()
