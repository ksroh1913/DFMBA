# -*- coding: utf-8 -*-
"""
종속변수(6개월 월세 변화율 g)와 전처리된 설명변수(M1·M2)를 변수 하나씩 차트로 보는 페이지를 만든다

값은 run_experiments.build() 가 만드는 모델 입력 그대로다 (ml/run_baseline.py 의 2차 시트·가공·결측 필터, 분석 표본 행만).
  y = g(t) = 100 x (R(t+5)/R(t-1) - 1)  : t월 말 기준 향후 6개월 월세 변화율 (%)
  x = t월 행의 설명변수 (2차 시트라 공표 시차 반영)
상관: 전체(지역 합친 표본), 지역내(지역 평균을 빼고 계산 = 모델의 지역 고정효과와 같은 기준)

  python ml_박준우/exp/build_feature_charts.py
출력: ml_박준우/output/06_종속변수와_설명변수.html (데이터를 파일 안에 넣어 그대로 열린다)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_experiments as R  # noqa: E402

rb = R.rb
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "feature_charts_template.html")
OUT = os.path.join(os.path.dirname(HERE), "output", "06_종속변수와_설명변수.html")
TAGS = {"수준": "수준", "12m차": "12개월 차이", "12m로그변화": "12개월 로그 변화(%)", "천명당12개월": "인구 천 명당 12개월 누적",
        "12개월누적log": "12개월 누적의 로그", "12개월누적log_12m차": "12개월 누적 로그의 12개월 차이",
        "log": "로그", "log_12m차": "로그의 12개월 차이"}
M1_LABEL = {"M1_월세_6개월변화": ("월세지수 직전 6개월 변화(%)", "100·(R(t-1)/R(t-7) − 1)"),
            "M1_월세_1개월변화": ("월세지수 직전 1개월 변화(%)", "100·(R(t-1)/R(t-2) − 1)"),
            "M1_월세_가속도": ("월세지수 가속도(%p)", "최근 3개월 변화 − 그 전 3개월 변화"),
            "M1_매매_6개월변화": ("매매가격지수 6개월 변화(%)", "100·(P(t)/P(t-6) − 1)")}


def rnd(v):
    return None if v is None or not np.isfinite(v) else float(f"{v:.4g}")


def describe(col):
    if col in M1_LABEL:
        return "M1", M1_LABEL[col][0], M1_LABEL[col][1]
    base, _, tag = col.partition("|")
    seoul = base.startswith("서울_")
    base = base[3:] if seoul else base
    vid, _, name = base.partition("_")
    return vid, ("서울시 " if seoul else "") + name.replace("_", " "), TAGS.get(tag, tag)


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return rnd(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 10 and np.std(a[m]) > 0 and np.std(b[m]) > 0 else None


def panel_payload(name, sheet, ycol, xlsx):
    d, m1, m2, _ = R.build({}, R.read_sheet(xlsx, sheet), ycol)
    months = sorted(d["month"].unique())
    regions = list(dict.fromkeys(d.sort_values(["region", "month"])["region"]))
    wide = lambda col: d.pivot(index="month", columns="region", values=col).reindex(index=months, columns=regions)
    y = wide("g")
    yd = d["g"] - d.groupby("region")["g"].transform("mean")
    feats = []
    for col in m1 + m2:
        w = wide(col)
        common = bool(np.allclose(w.values, w.values[:, :1], equal_nan=True))
        vid, label, how = describe(col)
        xd = d[col] - d.groupby("region")[col].transform("mean")
        feats.append({
            "f": col, "v": vid, "label": label, "how": how, "set": "M1" if col in m1 else "M2",
            "driver": rb.driver_of(col), "common": common,
            "s": {"전체": [rnd(v) for v in w.iloc[:, 0]]} if common else {r: [rnd(v) for v in w[r]] for r in regions},
            "r": corr(d[col].values.astype(float), d["g"].values.astype(float)),
            "r_in": corr(xd.values.astype(float), yd.values.astype(float)),
            "miss": rnd(float(d[col].isna().mean())),
        })
    print(f"  {name}: 지역 {len(regions)} · 시점 {len(months)} ({months[0]}~{months[-1]}) · 변수 {len(feats)}")
    return {"name": name, "regions": regions, "months": [f"{m // 100}-{m % 100:02d}" for m in months],
            "y": {r: [rnd(v) for v in y[r]] for r in regions}, "features": feats}


def main():
    xlsx = rb.latest_xlsx()
    print(f"입력: {os.path.basename(xlsx)}")
    panels = [panel_payload(n, s, y, xlsx) for n, (s, y) in rb.PANELS.items()]
    drivers = sorted({f["driver"] for p in panels for f in p["features"]})
    payload = {"source": os.path.basename(xlsx), "drivers": drivers, "panels": panels,
               "test_start": f"{rb.TEST_YEARS[0]}-01"}
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    with open(TEMPLATE, encoding="utf-8") as f:
        html = f.read().replace("__DATA__", data)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"출력: {os.path.relpath(OUT, R.BASE)} ({len(html) // 1024} KB)")


if __name__ == "__main__":
    main()
