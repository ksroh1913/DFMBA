"""F_v6 서브실험(S00~S17)과 F_v7 실험(R18·R19·R20~R24)을 같은 평가 기간(2021.01~2026.02, 1,054번)으로 다시 채점하고,
중간발표 입력(R00) 대비 차이를 6개월 블록 부트스트랩(2,000회, seed 0)으로 95% 구간을 낸다 (05_최종발표/code/boot17 과 같은 방법).
읽기만 함. 출력: out/rescore.csv (지표), out/rescore_boot.csv (차이·구간)
F_v6 앙상블 결과는 평가 끝이 2026.03이지만, 앙상블3 가중치는 전체 기간으로 계산하고 채점만 기간을 자르므로 2026.02까지 잘라 쓰면 같다.
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
H = os.path.dirname(HERE)
V6 = os.path.join(H, "06_F_v6_sub_experiments_12-04", "analysis", "output")
V7 = os.path.join(H, "07_F_v7_professor_feedback_12-04", "analysis", "output")
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

RUNS = [  # (코드, 폴더, 꼬리표, 묶음, 이름)
    ("R00", V7, "R00_Y월세RONE_X기준", "기준", "중간발표 입력 (경제변수 47)"),
    ("S01", V6, "S01_실거래X", "실거래 X", "+ 실거래 지수 X"),
    ("S02", V6, "S02_정책없음", "정책", "− 중간 정책(V078)"),
    ("S03", V6, "S03_정책교체_새정책만", "정책", "중간 정책 → 새 정책지수로 교체"),
    ("S04", V6, "S04_정책둘다", "정책", "+ 새 정책지수 (둘 다)"),
    ("S05", V6, "S05_심리지역차", "비정형·새 자료", "+ 심리 지역차"),
    ("S06", V6, "S06_규제지역", "비정형·새 자료", "+ 규제지역·실효 LTV"),
    ("S07", V6, "S07_역전세", "비정형·새 자료", "+ 역전세"),
    ("S08", V6, "S08_유튜브", "비정형·새 자료", "+ 유튜브 제목"),
    ("S09", V6, "S09_네이버검색량", "비정형·새 자료", "+ 네이버 검색량"),
    ("S10", V6, "S10_최종_실거래X+정책둘다", "조합", "팀 최종 ① = + 실거래 X + 새 정책"),
    ("S11", V6, "S11_전체추가", "조합", "+ 새 변수 전부"),
    ("S12", V6, "S12_실거래X+정책둘다+심리지역차", "조합", "팀 최종 ① + 심리 지역차"),
    ("S13", V6, "S13_기준32개", "변수 줄이기 (32개)", "중간발표 입력을 32개로"),
    ("S14", V6, "S14_최종32개", "변수 줄이기 (32개)", "팀 최종 ①을 32개로"),
    ("S15", V6, "S15_최종+심리32개", "변수 줄이기 (32개)", "팀 최종 ① + 심리 지역차, 32개"),
    ("S16", V6, "S16_모멘텀만", "경제변수 빼기", "월세 자체 흐름만 (경제변수 0)"),
    ("S17", V6, "S17_모멘텀+임대수급", "경제변수 빼기", "월세 자체 흐름 + ④ 임대시장 수급 4개"),
    ("R18", V7, "R18_Y월세RONE_X기준+정책+심리_32개", "교수님 의견 뒤 (실거래 X 뺌)", "32개 + 심리 지역차 + 새 정책"),
    ("R19", V7, "R19_Y월세RONE_X기준+심리_32개", "교수님 의견 뒤 (실거래 X 뺌)", "★ 최종: 32개 + 심리 지역차"),
    ("R24", V7, "R24_Y월세RONE_X기준+심리+네이버_32개", "교수님 의견 뒤 (실거래 X 뺌)", "최종 + 네이버 검색량"),
    ("R21", V7, "R21_X실거래STL계절조정", "다듬은 실거래 X", "+ 실거래 X (계절조정)"),
    ("R22", V7, "R22_X실거래계절조정3개월평균", "다듬은 실거래 X", "+ 실거래 X (계절조정 + 3개월 평균)"),
    ("R23", V7, "R23_X실거래12개월평균", "다듬은 실거래 X", "+ 실거래 X (12개월 평균)"),
]


def load(folder, tag):
    p = pd.read_csv(os.path.join(folder, f"모형결과_10차_{tag}", "predictions_h6.csv"), encoding="utf-8-sig")
    p = p[(p.W == 4) & (p.t >= "2021-01") & (p.t <= "2026-02")]
    d = {}
    for task in ("up", "dn"):
        c = p[p.task == task].pivot_table(index=["t", "region"], columns="model", values="pred")
        c = c.join(p[p.task == task].groupby(["t", "region"])[["y", "clim"]].first())
        c["E1"] = c[["RF", "ET", "XGB"]].mean(axis=1)
        d[task] = c.reset_index().sort_values(["t", "region"]).reset_index(drop=True)
    ens = [x for x in os.listdir(folder) if x.startswith(f"앙상블_{tag}_from202101_to2026")]
    e = pd.read_csv(os.path.join(folder, sorted(ens)[0], "앙상블예측_h6_W4.csv"), encoding="utf-8-sig")
    e = e[(e.t >= "2021-01") & (e.t <= "2026-02")].sort_values(["t", "region"]).reset_index(drop=True)
    d["reg"] = e[["t", "region", "y", "AR(Ridge)", "E1_트리동일가중", "E3_적응가중"]].rename(
        columns={"AR(Ridge)": "AR", "E1_트리동일가중": "E1", "E3_적응가중": "E3"})
    return d


def met(d, idx=None):
    r = {}
    g = d["reg"] if idx is None else d["reg"].iloc[idx]
    r["변화율 오차 (앙상블3)"] = (g.y - g.E3).abs().mean()
    for task, m, ko in (("up", "E1", "급등"), ("dn", "XGB", "급락")):
        c = d[task] if idx is None else d[task].iloc[idx]
        y = c.y.astype(int).values
        pr = c[m].values
        a = (pr >= c.clim.values).astype(int)
        r[ko + " PR-AUC"] = average_precision_score(y, pr)
        r[ko + " F1"] = f1_score(y, a, zero_division=0)
        r[ko + " BSS"] = 1 - np.mean((pr - y) ** 2) / np.mean((c.clim.values - y) ** 2)
    return r


D = {k: load(f, t) for k, f, t, _, _ in RUNS}
for k in D:   # 행 순서가 모두 같아야 같은 인덱스로 부트스트랩 가능
    for task in ("reg", "up", "dn"):
        assert (D[k][task][["t", "region"]].values == D["R00"][task][["t", "region"]].values).all(), (k, task)
n = len(D["R00"]["dn"])
months = sorted(D["R00"]["dn"].t.unique())
print("n", n, "months", len(months), months[0], months[-1])

rows = []
for k, f, t, grp, nm in RUNS:
    r = met(D[k])
    rows.append({"코드": k, "묶음": grp, "이름": nm, **r})
# 단순 모형(AR) 참고 행: 변화율 AR, 경보는 AR(Logit)
ar = {"reg": D["R00"]["reg"].assign(E3=D["R00"]["reg"].AR)}
for task in ("up", "dn"):
    ar[task] = D["R00"][task].assign(E1=D["R00"][task]["AR(Logit)"], XGB=D["R00"][task]["AR(Logit)"])
rows.insert(0, {"코드": "AR", "묶음": "참고", "이름": "단순 모형(AR, 지난 월세만)", **met(ar)})
S = pd.DataFrame(rows)
S.to_csv(os.path.join(OUT, "rescore.csv"), index=False, encoding="utf-8-sig")
print(S.round(3).to_string())

# 블록 부트스트랩: 모든 실험에 같은 표본(같은 달 블록)을 씀
pos = {m: np.where(D["R00"]["dn"].t.values == m)[0] for m in months}
blocks = [np.concatenate([pos[m] for m in months[i:i + 6]]) for i in range(0, len(months), 6)]
rng = np.random.default_rng(0)
base = {k: met(D[k]) for k in D}
acc = {k: [] for k in D if k != "R00"}
for b in range(2000):
    pick = rng.integers(0, len(blocks), len(blocks))
    idx = np.concatenate([blocks[i] for i in pick])
    try:
        m0 = met(D["R00"], idx)
        mm = {k: met(D[k], idx) for k in acc}
    except ValueError:
        continue
    for k in acc:
        acc[k].append({x: mm[k][x] - m0[x] for x in m0})
out = []
for k in acc:
    dd = pd.DataFrame(acc[k])
    for x in dd:
        lo, hi = np.percentile(dd[x], [2.5, 97.5])
        diff = base[k][x] - base["R00"][x]
        good = (lo > 0 or hi < 0)
        better = (diff < 0) if "오차" in x else (diff > 0)
        out.append({"코드": k, "지표": x, "차이": diff, "하한": lo, "상한": hi,
                    "판정": ("유의한 개선" if better else "유의한 악화") if good else "유의하지 않음"})
B = pd.DataFrame(out)
B.to_csv(os.path.join(OUT, "rescore_boot.csv"), index=False, encoding="utf-8-sig")
print(B[B.코드 == "R19"].round(3).to_string())
