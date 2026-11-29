# -*- coding: utf-8 -*-
"""단지(aptSeq) → 법정동(umdNm) 대응표. raw V006 구별 파일에서 두 열만 읽는다 (반복 실행, 이어하기).
출력 raw/_compact_rtms_v2/_aptseq_umd.csv (sido, aptSeq, umdNm)"""
import os, sys, time, glob, json
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import RAW_DIR
R = os.path.join(RAW_DIR, "4_임대시장수급전환구조", "V006_아파트전월세실거래")
OUT = os.path.join(RAW_DIR, "_compact_rtms_v2", "_aptseq_umd.csv"); ST = OUT + ".state.json"
t0 = time.time(); lim = float(sys.argv[1]) if len(sys.argv) > 1 else 100
done = json.load(open(ST)) if os.path.exists(ST) else []
files = sorted(glob.glob(os.path.join(R, "*", "V006_*.csv")))
todo = [f for f in files if os.path.relpath(f, R) not in done]
for f in todo:
    if time.time() - t0 > lim: break
    hdr = pd.read_csv(f, nrows=0, encoding="utf-8-sig").columns
    if not {"aptSeq", "umdNm"} <= set(hdr):
        print("열 없음:", os.path.relpath(f, R), list(hdr)[:6]); done.append(os.path.relpath(f, R)); json.dump(done, open(ST, "w")); continue
    d = pd.read_csv(f, usecols=["aptSeq", "umdNm"], dtype=str, encoding="utf-8-sig").dropna()
    m = d.groupby("aptSeq")["umdNm"].agg(lambda s: s.mode().iloc[0]).reset_index()
    m.insert(0, "sido", os.path.basename(os.path.dirname(f)))
    m.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False, encoding="utf-8-sig")
    done.append(os.path.relpath(f, R)); json.dump(done, open(ST, "w"))
print(f"{len(done)}/{len(files)} 완료 ({time.time()-t0:.0f}s)")
