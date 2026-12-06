"""F_v7 8단계: 새 정책을 넣은 것과 뺀 것의 차이가 우연인지 — 월 단위 블록 부트스트랩(블록 6개월, 2000번).
짝: R04 − R00 (월세), M02 − M01 (매매). 지표: 변화율 MAE(E3·ET·E2), 급락·급등 Brier.
"""
import os
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE); OUT = os.path.join(EXP, "analysis", "output")
def ens(tag):
    return pd.read_csv(os.path.join(OUT, f"앙상블_{tag}_from202101_to202602", "앙상블예측_h6_W4.csv"), encoding="utf-8-sig")
rng = np.random.default_rng(0)
rows = []
for lab, a, b in (("월세(R-ONE)", "R04_Y월세RONE_X기준+새정책", "R00_Y월세RONE_X기준"), ("매매", "M02_Y매매_X기준+새정책", "M01_Y매매_X기준")):
    A, B = ens(a), ens(b)
    m = A.merge(B, on=["t", "region"], suffixes=("_a", "_b"))
    for col, kind in (("E3_적응가중", "MAE"), ("ET", "MAE"), ("E2_트리+추세", "MAE"), ("Pdn_XGB", "Brier dn"), ("Pup_E1", "Brier up")):
        if kind == "MAE":
            d = (m.y_a - m[col + "_a"]).abs() - (m.y_b - m[col + "_b"]).abs(); base = (m.y_b - m[col + "_b"]).abs().mean()
        else:
            yy = m["y_dn_a"] if "dn" in kind else m["y_up_a"]
            d = (m[col + "_a"] - yy) ** 2 - (m[col + "_b"] - yy) ** 2; base = ((m[col + "_b"] - yy) ** 2).mean()
        mon = d.groupby(m.t).mean().values; n = len(mon); L = 6
        bs = []
        for _ in range(2000):
            st = rng.integers(0, n - L + 1, size=int(np.ceil(n / L)))
            bs.append(np.concatenate([mon[s:s + L] for s in st])[:n].mean())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append({"Y": lab, "지표": f"{kind} {col.split('_')[0]}", "넣지 않음": base, "차이(넣음−안 넣음)": mon.mean(), "상대 차이": mon.mean() / base,
                     "95% 구간 아래": lo, "95% 구간 위": hi, "판정": "유의미한 개선" if hi < 0 else ("유의미한 악화" if lo > 0 else "유의미한 차이 없음")})
R = pd.DataFrame(rows); R.to_csv(os.path.join(EXP, "out", "08_정책효과_부트스트랩.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250); print(R.round(4).to_string(index=False))
