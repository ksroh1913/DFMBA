"""F_v7 7단계: 교수님 의견 대응 보고서 HTML → out/F_v7_교수의견_대응.html
읽는 것: out/03_Y진단.csv, 03_정책x매매월세_상관.csv, 04_핵심지표.csv, 04_long.csv, 05_국면별.csv, 05_시도별.csv, fig1~3.png, TEXT(07_text.py)
"""
import base64
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
RES = os.path.join(EXP, "out")


def rd(f):
    return pd.read_csv(os.path.join(RES, f), encoding="utf-8-sig")


def img(f):
    return f'<img src="data:image/png;base64,{base64.b64encode(open(os.path.join(RES, f), "rb").read()).decode()}">'


def fmt(x, pct=False):
    if pd.isna(x):
        return "–"
    if isinstance(x, str):
        return x
    if not pct and float(x).is_integer() and abs(x) >= 1:
        return f"{int(x)}"
    return f"{100 * x:.1f}%" if pct else (f"{x:.3f}" if abs(x) < 100 else f"{x:.0f}")


def table(df, pct_cols=(), first_bold=True, hl=None):
    h = "<div class='scroll'><table class='t'><tr>" + "".join(f"<th>{c}</th>" for c in df.columns) + "</tr>"
    for _, r in df.iterrows():
        cls = " class='base'" if hl and hl(r) else ""
        h += f"<tr{cls}>" + "".join(
            f"<td class='{'n' if (i == 0 and first_bold) else ''}'>{fmt(v, c in pct_cols)}</td>" for i, (c, v) in enumerate(r.items())) + "</tr>"
    return h + "</table></div>"


exec(open(os.path.join(HERE, "07_text.py"), encoding="utf-8").read())   # TEXT dict + 표 가공 (결과 보고 쓴 해설)

CSS = """
body{font-family:'Malgun Gothic','Apple SD Gothic Neo',sans-serif;margin:0;background:#F4F5F7;color:#1d2333}
header{background:#1F2A44;color:#fff;padding:18px 28px}header h1{margin:0;font-size:22px}header p{margin:4px 0 0;color:#C9D1E3;font-size:13px}
nav{display:flex;gap:4px;padding:0 24px;background:#1F2A44;position:sticky;top:0;z-index:5;flex-wrap:wrap}
nav button{background:#2D3A5C;color:#DDE3F0;border:0;padding:10px 16px;font-size:14px;cursor:pointer;border-radius:6px 6px 0 0;font-family:inherit}
nav button.on{background:#F4F5F7;color:#1F2A44;font-weight:bold}
section{display:none;padding:22px 30px;max-width:1500px}section.on{display:block}
h2{margin:0 0 6px;font-size:21px}h3{font-size:16px;margin:24px 0 8px;border-left:4px solid #D9692B;padding-left:8px}
.lead{background:#fff;border-left:5px solid #1F2A44;padding:12px 16px;margin:10px 0 16px;font-size:15px;line-height:1.6}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:16px}.card{background:#fff;border-radius:8px;padding:12px 16px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
.card h4{margin:2px 0 6px;font-size:14.5px}.card ul{margin:4px 0;padding-left:18px;line-height:1.55;font-size:13.5px}
.ok{border-top:4px solid #2E8B57}.no{border-top:4px solid #C0392B}.mid{border-top:4px solid #E9A23B}
img{max-width:100%;background:#fff;border-radius:8px;padding:6px;box-sizing:border-box}
table.t{border-collapse:collapse;background:#fff;font-size:12.5px;margin:6px 0}table.t th{background:#1F2A44;color:#fff;padding:6px 8px;font-weight:normal;border:1px solid #3A4766}
table.t td{padding:5px 8px;border:1px solid #E1E4EA;text-align:right;white-space:nowrap}table.t td.n{text-align:left;font-weight:bold;white-space:normal;min-width:200px}
tr.base td{background:#FFF4CC!important}.scroll{overflow-x:auto;max-width:100%}.cap{font-size:12px;color:#666;margin:2px 0 14px}
"""
tabs = ["1. 최종 결론", "2. 실거래 Y 다듬기 (13가지)", "3. 다듬은 실거래 X", "4. 국면·지역별 성과", "5. 예측 기간 3·6·12개월", "6. 정책지수 × 매매지수", "7. 발표 반영 방법"]
nav = "".join(f"<button class='{'on' if i == 0 else ''}' onclick='go({i})'>{t}</button>" for i, t in enumerate(tabs))
secs = "".join(f"<section class='{'on' if i == 0 else ''}'>{TEXT[i]}</section>" for i in range(len(tabs)))
html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>교수님 의견 대응 (F_v7)</title><style>{CSS}</style></head><body>
<header><h1>12/04 교수님 의견 대응 — 실거래 계절조정 Y · 국면별 성과 · 정책 × 매매</h1>
<p>2026-12-04 · 최종 모형 코드(rolling_models·ensemble_eval) 그대로 · 4년 창 · 6개월 뒤 · 평가 2021.01~2026.02 (62개월 × 17개 시도)</p></header>
<nav>{nav}</nav>{secs}
<script>function go(i){{document.querySelectorAll('section').forEach((s,k)=>s.classList.toggle('on',k==i));document.querySelectorAll('nav button').forEach((b,k)=>b.classList.toggle('on',k==i));window.scrollTo(0,0)}}</script></body></html>"""
open(os.path.join(RES, "F_v7_교수의견_대응.html"), "w", encoding="utf-8").write(html)
print("저장", os.path.join(RES, "F_v7_교수의견_대응.html"))
