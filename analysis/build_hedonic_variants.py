# -*- coding: utf-8 -*-
"""
[Y 교체·X 추가 비교용] 헤도닉 대체 지수(연식고정, 실거래월세지수_v3/헤도닉대체_17시도.csv)로 학습 데이터를 만든다.

  모형입력표_10차_values_hedT_v3.csv   타깃 교체: G6·past1·past3·past6·R_last 를 헤도닉 지수(원값)로. 부동산원 지수의 1·3·6개월 변화율은 REB_past* 로 입력에 남김
  모형입력표_10차_values_hedT3_v3.csv  타깃 교체: 헤도닉 지수의 3개월 후행 평균(잡음 완화)으로 같은 처리
  모형입력표_10차_values_hedin_v3.csv  입력 추가: 부동산원 타깃 그대로(rtmsin_v3), 헤도닉 지수의 t−1 기준 1·3·6개월 변화율 HED_past* 3열 추가
규칙은 10차와 동일: 결정월 t 에 알 수 있는 지수는 t−1 월까지. G6_t = 100·(I_{t+5}/I_{t−1} − 1), past_k = 100·(I_{t−1}/I_{t−1−k} − 1). G6 는 2015-07 이후만
급등·급락 임계는 평가 전 구간(2015-07~2020-06) G6 의 |평균|+표준편차 → 임계.json 에 기록 (rolling_models.py 에 THR_UP/THR_DN 환경변수로 넘김)
사용  python analysis/build_hedonic_variants.py            (17개 시도)
      python analysis/build_hedonic_variants.py --gu       (서울 25개 구: 헤도닉대체_서울구.csv → 모형입력표_10차_values_서울구_hedT.csv / _hedT3.csv)
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import ANALYSIS_OUTPUT_DIR as A
GU = "--gu" in sys.argv
IDX = os.path.join(A, "실거래월세지수_v3")


def feats_from(I, pairs):
    months = pd.period_range(I.index.min(), "2027-12", freq="M").strftime("%Y-%m")
    I = I.reindex(months)
    def feat(region, t):
        s = I[region]; i = list(s.index).index(t)
        f = lambda a, b: 100 * (s.iloc[a] / s.iloc[b] - 1) if a < len(s) and b >= 0 else np.nan
        return dict(G6=f(i + 5, i - 1), past1=f(i - 1, i - 2), past3=f(i - 1, i - 4), past6=f(i - 1, i - 7), R_last=s.iloc[i - 1])
    return pd.DataFrame([dict(region=rg, 결정월=t, **feat(rg, t)) for rg, t in pairs])


def swap_target(v, F, keep_prefix):
    T = v.copy()
    for k in ["past1", "past3", "past6"]:
        T[f"{keep_prefix}_{k}"] = v[k].values            # 원래 타깃(부동산원)의 모멘텀은 입력으로 남김
    for c in ["G6", "past1", "past3", "past6", "R_last"]:
        T[c] = F[c].values
    T.loc[T["결정월"] < "2015-07", "G6"] = np.nan
    return T


def thr(T):
    s = T.loc[(T["결정월"] >= "2015-07") & (T["결정월"] <= "2020-06"), "G6"].dropna()
    return round(abs(s.mean()) + s.std(), 2), round(s.mean(), 3), round(s.std(), 3)


def main():
    out = {}
    if not GU:
        v = pd.read_csv(os.path.join(A, "모형입력표_10차_values_rtmsin_v3.csv"), encoding="utf-8-sig")
        h = pd.read_csv(os.path.join(IDX, "헤도닉대체_17시도.csv"), encoding="utf-8-sig")
        I = h.pivot_table(index="연월", columns="시도", values="지수_헤도닉대체").sort_index()
        pairs = list(zip(v.region, v.결정월))
        for tag, J in (("hedT", I), ("hedT3", I.rolling(3).mean())):
            F = feats_from(J, pairs); T = swap_target(v, F, "REB")
            T.to_csv(os.path.join(A, f"모형입력표_10차_values_{tag}_v3.csv"), index=False, encoding="utf-8-sig")
            out[tag] = dict(zip(["임계", "사전평균", "사전SD"], thr(T))); print(tag, T.shape, out[tag])
        F = feats_from(I, pairs); N = v.copy()
        for k in ["past1", "past3", "past6"]:
            N[f"HED_{k}"] = F[k].values
        N.to_csv(os.path.join(A, "모형입력표_10차_values_hedin_v3.csv"), index=False, encoding="utf-8-sig"); print("hedin", N.shape)
        jp = os.path.join(A, "임계_헤도닉타깃.json")
    else:
        v = pd.read_csv(os.path.join(A, "모형입력표_10차_values_서울구.csv"), encoding="utf-8-sig")
        h = pd.read_csv(os.path.join(IDX, "헤도닉대체_서울구.csv"), encoding="utf-8-sig")
        I = h.pivot_table(index="연월", columns="구", values="지수_헤도닉대체").sort_index()
        miss = sorted(set(v.region) - set(I.columns)); assert not miss, f"헤도닉 지수에 없는 구: {miss}"
        pairs = list(zip(v.region, v.결정월))
        for tag, J in (("hedT", I), ("hedT3", I.rolling(3).mean())):
            F = feats_from(J, pairs); T = swap_target(v, F, "REB")
            T.to_csv(os.path.join(A, f"모형입력표_10차_values_서울구_{tag}.csv"), index=False, encoding="utf-8-sig")
            out[tag] = dict(zip(["임계", "사전평균", "사전SD"], thr(T))); print("서울구", tag, T.shape, out[tag])
        out["base"] = dict(zip(["임계", "사전평균", "사전SD"], thr(v))); print("서울구 base(부동산원 구 지수)", out["base"])
        jp = os.path.join(A, "임계_헤도닉타깃_서울구.json")
    json.dump(out, open(jp, "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("임계 저장", jp)


if __name__ == "__main__":
    main()
