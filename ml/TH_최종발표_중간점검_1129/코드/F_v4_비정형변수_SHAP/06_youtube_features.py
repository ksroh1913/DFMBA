"""F_v4 6단계: 유튜브 제목 → 시도 × 월 변수 (결정월 s에는 s−1월까지 올라온 영상만).
1) 부동산 제목만: 부동산·아파트·집값·전세·월세·청약·분양·매매·재건축·재개발·임대·주택·입지·임장 중 하나 포함
2) 지역: 시도 이름 + 시군구 이름(시군구 코드표, '중구·동구' 같은 겹치는 이름 제외) + 대표 지명(강남·분당·송도·해운대 등)
3) 감성: 긍정 단어(상승·급등·폭등·반등·신고가·불장·호재·회복…) − 부정 단어(하락·급락·폭락·붕괴·역전세·깡통·경매·미분양·거품…)
변수 (영상 수가 해마다 크게 늘어나므로 비율·상대값만 사용, 3개월 합산으로 안정화):
   YT_언급비중     그 시도가 나온 영상 ÷ 전체 부동산 영상 × 100
   YT_관심급증     최근 3개월 언급 수 ÷ 그 전 12개월 월평균의 3배 (1보다 크면 평소보다 많이 다룸)
   YT_감성         그 시도 영상의 (긍정 − 부정) ÷ 영상 수 × 100  (3개월 합산, 10개 미만이면 비움)
   YT_감성_전국    전체 부동산 영상의 같은 값
   YT_감성_지역차  YT_감성 − YT_감성_전국
출력: work/features_yt.pkl, out/06_유튜브_연도별.csv, out/06_유튜브_vs_Y.png
"""
import importlib.util
import os
import re

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(EXP))
SIDO = ["서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종", "경기", "강원", "충북", "충남", "전북", "전남", "경북", "경남", "제주"]
v = pd.read_csv(os.path.join(ROOT, "02_데이터", "3_새자료", "유튜브_부동산제목_11-29", "영상제목.csv"), encoding="utf-8-sig")
v = v[~v["채널"].str.contains("시애틀|펜션", na=False)]                       # 해외·펜션 매물 채널 제외
HOUSE = "부동산|아파트|집값|전세|월세|청약|분양|매매|재건축|재개발|임대|주택|입지|임장|내집|갭투자|빌라|오피스텔"
v = v[v["제목"].str.contains(HOUSE, na=False)].copy()
v["P"] = pd.PeriodIndex(v["게시일"].str[:7], freq="M")

spec = importlib.util.spec_from_file_location("sgg", os.path.join(ROOT, "01_깃허브원본", "DFMBA", "sgg_codes.py"))
sg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sg)
alias = {s: {s} for s in SIDO}
names = {}
for sd, nm in sg.SGG.values():
    for part in re.split(r"(?<=시)", nm):                                    # '수원시장안구' → '수원시', '장안구'
        if len(part) >= 3:                                                    # 접미사(시·군·구)가 붙은 이름만: '원주'는 '전원주택', '무주'는 '무주택'과 겹침
            names.setdefault(part, set()).add(sd)
for full, sds in names.items():
    if len(sds) == 1 and full not in ("광주시",):                            # 여러 시도에 같은 이름(중구·동구 등)·경기 광주시(광주광역시와 혼동)는 제외
        alias[next(iter(sds))].add(full)
for sd, nm in sg.SGG.values():                                                # 서울 구 이름은 접미사 없이도 흔히 씀(강남·송파…)
    if sd == "서울" and nm.endswith("구") and len(nm) >= 3 and nm not in ("중구",):
        alias["서울"].add(nm[:-1])
EXTRA = {"서울": ["강남", "서초", "송파", "잠실", "목동", "여의도", "용산", "성수", "마용성", "노도강", "한강"], "경기": ["분당", "판교", "동탄", "일산", "광교", "평촌", "위례", "과천", "수도권"],
         "인천": ["송도", "청라", "검단"], "부산": ["해운대", "센텀"], "대구": ["수성"], "대전": ["둔산", "도안"], "세종": ["세종"], "충남": ["천안", "아산"], "충북": ["청주", "오송"],
         "경남": ["창원", "김해"], "전북": ["전주"], "강원": ["원주", "춘천", "강릉"], "제주": ["제주"], "경북": ["포항", "구미"], "전남": ["여수", "순천", "광양"], "울산": ["울산"], "광주": ["광주"]}
for s, ws in EXTRA.items():
    alias[s].update(ws)
pat = {s: re.compile("|".join(sorted(map(re.escape, ws), key=len, reverse=True))) for s, ws in alias.items()}
POS = re.compile("상승|급등|폭등|반등|신고가|불장|호재|회복|오른다|오릅니다|올랐|뛴다|들썩|과열|품귀|최고가")
NEG = re.compile("하락|급락|폭락|붕괴|역전세|깡통|경매|미분양|거품|손절|떨어|위기|침체|공포|망했|하락세|매물 폭탄|급매")
v["sent"] = v["제목"].map(lambda t: (1 if POS.search(t) else 0) - (1 if NEG.search(t) else 0))
months = pd.period_range("2011-01", "2026-09", freq="M")
tot = v.groupby("P").size().reindex(months, fill_value=0)
nat_s = v.groupby("P")["sent"].sum().reindex(months, fill_value=0)
r3 = lambda x: x.rolling(3, min_periods=1).sum()  # noqa: E731
feat = {k: pd.DataFrame(index=months, columns=SIDO, dtype=float) for k in ("YT_언급비중", "YT_관심급증", "YT_감성", "YT_감성_전국", "YT_감성_지역차")}
nat_sent = r3(nat_s) / r3(tot).where(r3(tot) >= 10) * 100
for s in SIDO:
    hit = v["제목"].str.contains(pat[s])
    n = v[hit].groupby("P").size().reindex(months, fill_value=0)
    ss = v[hit].groupby("P")["sent"].sum().reindex(months, fill_value=0)
    feat["YT_언급비중"][s] = r3(n) / r3(tot).where(r3(tot) >= 10) * 100
    feat["YT_관심급증"][s] = r3(n) / (n.shift(3).rolling(12, min_periods=6).mean() * 3).where(lambda x: x > 0)
    feat["YT_감성"][s] = r3(ss) / r3(n).where(r3(n) >= 10) * 100
    feat["YT_감성_전국"][s] = nat_sent
    feat["YT_감성_지역차"][s] = feat["YT_감성"][s] - nat_sent
feat = {k: w.shift(1) for k, w in feat.items()}                              # 결정월 s에는 s−1월까지
pd.to_pickle(feat, os.path.join(EXP, "work", "features_yt.pkl"))

yr = pd.DataFrame({"부동산 영상 수": v.groupby(v["P"].dt.year).size(),
                   "지역 언급 영상 수": v[v["제목"].str.contains("|".join(p.pattern for p in pat.values()))].groupby(v["P"].dt.year).size(),
                   "감성 평균(×100)": v.groupby(v["P"].dt.year)["sent"].mean().mul(100).round(1)})
yr.to_csv(os.path.join(EXP, "out", "06_유튜브_연도별.csv"), encoding="utf-8-sig")
print(yr.to_string())
print("부동산 제목", len(v), "개 / 시도별 언급 영상 수:", {s: int(v["제목"].str.contains(pat[s]).sum()) for s in SIDO})

# 그림: 연도별 영상 수 / 서울 감성 vs Y / 전국 감성 vs 17개 시도 평균 Y
base = pd.read_csv(os.path.join(EXP, "실행E_전체", "analysis", "output", "모형입력표_10차_values.csv"), encoding="utf-8-sig")
base["P"] = pd.PeriodIndex(base["결정월"], freq="M")
Y = base.pivot(index="P", columns="region", values="G6").loc["2015-07":"2026-03"]
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11})
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
ax[0].bar(yr.index.astype(str), yr["부동산 영상 수"], color="#9AA5B8")
ax[0].set_title("① 부동산 영상 수 (연도별): 2019년 이후 급증", loc="left")
for a, (w, y, ttl) in zip(ax[1:], ((feat["YT_감성"]["서울"], Y["서울"], "② 서울: 유튜브 감성(초록) vs Y(파란 점선)"),
                                  (feat["YT_감성_전국"]["서울"], Y.mean(axis=1), "③ 전국: 유튜브 감성 vs Y(17개 시도 평균)"))):
    w = w.loc["2017-01":"2026-03"]
    a.plot(w.index.to_timestamp(), w.values, color="#2A9D8F", lw=2)
    a.set_title(ttl, loc="left")
    a2 = a.twinx()
    a2.plot(y.index.to_timestamp(), y.values, color="#2F6DB5", ls="--", lw=1.6)
    a2.axhline(0, color="#2F6DB5", lw=0.5, alpha=0.5)
    c = pd.concat([w, y], axis=1).dropna()
    a.text(0.01, 0.03, f"Y와 상관 {c.iloc[:, 0].corr(c.iloc[:, 1]):+.2f} (2018~)", transform=a.transAxes, fontsize=10,
           bbox=dict(facecolor="white", edgecolor="#D5DAE3", boxstyle="round,pad=0.3"))
plt.tight_layout()
plt.savefig(os.path.join(EXP, "out", "06_유튜브_vs_Y.png"), dpi=120)

ok = []
for k in ("YT_언급비중", "YT_관심급증", "YT_감성", "YT_감성_전국", "YT_감성_지역차"):
    w = feat[k].loc["2018-01":"2026-03"]
    cors = [w[s].corr(Y[s]) for s in SIDO if s in Y]
    ok.append({"변수": k, "평가기간 결측%": round(feat[k].loc["2021-01":"2026-03"].isna().mean().mean() * 100, 1), "Y와 상관(시도별 중앙값, 2018~)": round(np.nanmedian(cors), 2)})
print(pd.DataFrame(ok).to_string(index=False))
