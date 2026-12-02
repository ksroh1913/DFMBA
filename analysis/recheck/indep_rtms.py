# -*- coding: utf-8 -*-
"""
V006(월세비중 Δ12)·V007(매매 신고건수 100·로그Δ12) 독립 재계산 — main 브랜치 건별 원자료(V006_*/V007_* .csv.gz)에서 직접 센다.
실행: RTMS_DIR=<V006_*.csv.gz·V007_*.csv.gz 폴더> python analysis/recheck/indep_rtms.py
지역: 파일 이름이 아니라 시군구코드(sggCd) 앞 두 자리로 정한다(29 광주·46 전남, 2026 통합 코드 12 는 옛 광주 5개 구만 광주).
"""
import glob, os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import indep as I

D = os.environ.get("RTMS_DIR", os.path.join(I.ROOT, "raw_rtms_main"))   # main 브랜치 raw/…/V006_*·V007_* 시도별 .csv.gz 를 한 폴더에 모은 곳
PFX = {"11": "서울", "26": "부산", "27": "대구", "28": "인천", "29": "광주", "30": "대전", "31": "울산", "36": "세종", "41": "경기",
       "42": "강원", "51": "강원", "43": "충북", "44": "충남", "45": "전북", "52": "전북", "46": "전남", "47": "경북", "48": "경남", "50": "제주"}


def sido(code):
    c = str(code)
    if c.startswith("12"):
        return "광주" if c in I.GJ_GU else "전남"
    return PFX.get(c[:2])


COLS = {"V006": ["sggCd", "dealYear", "dealMonth", "dealDay", "monthlyRent", "deposit", "aptSeq", "floor", "excluUseAr", "contractType"],
        "V007": ["sggCd", "dealYear", "dealMonth", "dealDay", "cdealType", "cdealDay", "aptSeq", "floor", "excluUseAr", "dealAmount"]}


def agg(kind):
    """파일 하나씩 읽어 (월, 시도) 집계만 남긴다"""
    parts, info = [], dict(rows=0, mismatch=0, unknown=0, dup=0, canc=0, last=None, codes12=set())
    for p in sorted(glob.glob(f"{D}/{kind}_*.csv.gz")):
        d = pd.read_csv(p, dtype=str, encoding="utf-8-sig", usecols=COLS[kind])
        fn = os.path.basename(p).split("_")[1].split(".")[0]
        d["sido"] = d.sggCd.map(sido)
        info["rows"] += len(d); info["mismatch"] += int((d.sido != fn).sum()); info["unknown"] += int(d.sido.isna().sum())
        info["codes12"] |= set(d.loc[d.sggCd.str.startswith("12"), "sggCd"].unique())
        d["m"] = pd.PeriodIndex(pd.to_datetime(d.dealYear + "-" + d.dealMonth.str.zfill(2), format="%Y-%m"), freq="M")
        info["last"] = max(info["last"], d.m.max()) if info["last"] is not None else d.m.max()
        dupmask = d.duplicated(subset=COLS[kind]); info["dup"] += int(dupmask.sum())
        if kind == "V006":
            w = (pd.to_numeric(d.monthlyRent.str.replace(",", ""), errors="coerce").fillna(0) > 0).astype(int)
            parts.append(pd.DataFrame({"m": d.m, "sido": d.sido, "w": w, "dup": dupmask.astype(int)}).groupby(["m", "sido"])
                         .agg(n=("w", "size"), w=("w", "sum"), n_dedup=("dup", lambda s: int((s == 0).sum())),
                              w_dedup=("w", lambda s: 0)).reset_index().assign(w_dedup=lambda x: x.w_dedup))
            # 중복 제거 판 월세 건수
            dd = d[~dupmask].assign(w=w[~dupmask]).groupby(["m", "sido"]).w.sum().rename("w_dedup2").reset_index()
            parts[-1] = parts[-1].drop(columns="w_dedup").merge(dd, on=["m", "sido"], how="left")
        else:
            canc = d.cdealType.fillna("").str.strip().ne("") | d.cdealDay.fillna("").str.strip().ne("")
            info["canc"] += int(canc.sum())
            parts.append(pd.DataFrame({"m": d.m[~canc], "sido": d.sido[~canc]}).groupby(["m", "sido"]).size().rename("n").reset_index())
        del d
    g = pd.concat(parts).groupby(["m", "sido"]).sum()
    return g, info


def main():
    g, info = agg("V006")
    print("V006", {k: (sorted(v)[:10] if isinstance(v, set) else v) for k, v in info.items()})
    share = (100 * g.w / g.n).unstack().reindex(index=I.MONTHS, columns=I.SIDO)
    share2 = (100 * g.w_dedup2 / g.n_dedup).unstack().reindex(index=I.MONTHS, columns=I.SIDO)
    h, info7 = agg("V007")
    print("V007", {k: (sorted(v)[:10] if isinstance(v, set) else v) for k, v in info7.items()})
    n = h.n.unstack().reindex(index=I.MONTHS, columns=I.SIDO)
    V = {"V006": I.lag(share - share.shift(12), 1), "V006_중복제거": I.lag(share2 - share2.shift(12), 1),
         "V007": I.lag(I.ld(n, 12), 1)}
    R = I.compare(V)
    pd.set_option("display.width", 250)
    print(R.drop(columns=["열"]).to_string(index=False))
    R.to_csv(os.path.join(I.OUT, "독립재계산_비교_RTMS.csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
