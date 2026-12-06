"""Dashboard analitis: Analisis Segmentasi dan Klasifikasi Profil Nasabah Pensiun
Bank BTN KC Pematang Siantar (K-Means, Random Forest, SAW).

Konsep visual: "buku tabungan pensiun". Kotak bulanan, garis buku, dan cap prioritas
dipakai sebagai bahasa visual yang sama di semua halaman."""
import os, json, html, io, zipfile, tempfile, hashlib
import numpy as np, pandas as pd, joblib
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

st.set_page_config(page_title="Analisis Profil Nasabah Pensiun", page_icon=":material/savings:", layout="wide")
APP_DIR = os.path.dirname(os.path.abspath(__file__))
A = os.environ.get("FOLDER_ARTEFAK", "artefak")
if not os.path.isabs(A) and not os.path.isdir(A): A = os.path.join(APP_DIR, A)
ARTEFAK_WAJIB = ["data_segmen.csv", "k_eval.csv", "ari.csv", "profil.csv", "centroid.csv", "kriteria_saw.csv", "mdi.csv",
                 "permutation.csv", "confusion.csv", "class_report.csv", "model_rf.joblib", "meta.json"]

# ======================================================================
# Token desain
# ======================================================================
INK, BLUE, SKY, PAPER, LINE, GOLD, MUTED = "#0F2744", "#1452CC", "#E7EEFA", "#F2F5F9", "#D8E0EA", "#F5A524", "#5B6B80"
WARNA_PRI = {"Prioritas 1": "#E0483E", "Prioritas 2": "#F5A524", "Prioritas 3": "#1452CC", "Prioritas 4": "#94A3B8"}
TEKS_PRI = {"Prioritas 1": "#fff", "Prioritas 2": INK, "Prioritas 3": "#fff", "Prioritas 4": INK}
PAL_SEG = ["#0F9D8A", "#6457D9", "#C2417A", "#2E86DE", "#8A6D1E", "#3F4C63", "#D9682B", "#4C9A2A", "#9B4DCA", "#1F6F8B"]
FONT = "'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', sans-serif"
DISPLAY = "'Bricolage Grotesque', 'Plus Jakarta Sans', system-ui, sans-serif"

pio.templates["btn"] = go.layout.Template(layout=dict(
    font=dict(family=FONT, color=INK, size=13), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    title=dict(font=dict(family=DISPLAY, size=17, color=INK, weight=600), x=0.0, xanchor="left", y=0.97, yanchor="top"),
    colorway=PAL_SEG,
    xaxis=dict(gridcolor="#E9EEF5", linecolor=LINE, zerolinecolor=LINE, automargin=True, tickfont=dict(color=MUTED)),
    yaxis=dict(gridcolor="#E9EEF5", linecolor=LINE, zerolinecolor=LINE, automargin=True, tickfont=dict(color=MUTED)),
    legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.0, x=0, title_text="", font=dict(size=12)),
    margin=dict(l=6, r=6, t=64, b=6), hoverlabel=dict(font_family=FONT, bgcolor=INK, bordercolor=INK, font_color="#fff"),
    hovermode="closest"))
pio.templates.default = "btn"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,600;12..96,700;12..96,800&family=Plus+Jakarta+Sans:ital,wght@0,400;0,500;0,600;0,700;1,500&display=swap');
:root {{ --ink:{INK}; --blue:{BLUE}; --sky:{SKY}; --paper:{PAPER}; --line:{LINE}; --gold:{GOLD}; --muted:{MUTED}; }}
html, body, .stApp, .stMarkdown, button, input, textarea, select, [data-testid="stWidgetLabel"] {{ font-family: {FONT}; }}
.stApp {{ background: var(--paper); color: var(--ink); }}
.block-container {{ padding-top: 4.6rem; padding-bottom: 4rem; max-width: 1320px; }}
h1, h2, h3, h4 {{ font-family: {DISPLAY}; color: var(--ink); letter-spacing: -0.025em; }}
.num, b, .big {{ font-variant-numeric: tabular-nums; }}
:focus-visible {{ outline: 3px solid var(--gold) !important; outline-offset: 2px; }}

/* ---------- navigasi atas ---------- */
header[data-testid="stHeader"] {{ background: rgba(242,245,249,.86); backdrop-filter: blur(10px); border-bottom: 1px solid var(--line); }}
header[data-testid="stHeader"] a {{ border-radius: 999px !important; }}

/* ---------- kepala halaman ---------- */
.ph {{ margin: .2rem 0 1.5rem; padding-left: 1rem; border-left: 6px solid var(--gold); }}
.ph h1 {{ font-size: clamp(1.8rem, 3.2vw, 2.6rem); font-weight: 750; margin: 0 0 .35rem; padding: 0; line-height: 1.05; }}
.ph p {{ color: var(--muted); margin: 0; max-width: 70ch; line-height: 1.5; }}

/* ---------- hero ---------- */
.hero {{ position: relative; display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.02fr); gap: 2.2rem; background: var(--ink);
         border-radius: 30px; padding: 2.4rem; margin: .1rem 0 2rem; overflow: hidden; color: #fff;
         box-shadow: 0 30px 60px -30px rgba(15,39,68,.55); }}
.hero::before {{ content: ""; position: absolute; inset: auto -8rem -12rem auto; width: 30rem; height: 30rem; border-radius: 50%;
                 border: 70px solid rgba(245,165,36,.09); pointer-events: none; }}
.hero-copy {{ position: relative; display: flex; flex-direction: column; }}
.hero .org {{ display: inline-flex; gap: .55rem; align-items: center; color: #A9BDD9; font-weight: 600; font-size: .86rem; }}
.hero .org i {{ width: .7rem; height: .7rem; border-radius: 3px; background: var(--gold); display: inline-block; }}
.hero h1 {{ color: #fff; font-size: clamp(1.9rem, 3.4vw, 3.05rem); font-weight: 750; line-height: 1.02; letter-spacing: -0.035em;
            margin: 1.1rem 0 1rem; padding: 0; max-width: 17ch; font-variation-settings: "opsz" 96; }}
.hero p.lead {{ color: #C8D6EA; line-height: 1.6; max-width: 50ch; margin: 0; font-size: 1.02rem; }}
.hero p.lead b {{ color: #fff; }}
.stats {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); margin-top: auto; padding-top: 2rem; }}
.stats div {{ color: #A9BDD9; font-size: .8rem; line-height: 1.3; padding: .2rem .9rem 0; border-left: 1px solid rgba(255,255,255,.14); }}
.stats div:first-child {{ border-left: 0; padding-left: 0; }}
.stats b {{ display: block; color: #fff; font-family: {DISPLAY}; font-size: clamp(1.5rem, 2.4vw, 2.1rem); font-weight: 700; letter-spacing: -0.03em; margin-bottom: .15rem; }}

/* ---------- buku saldo (elemen khas) ---------- */
.ledger {{ position: relative; background: #FBFCFE; color: var(--ink); border-radius: 18px; padding: 1.5rem 1.5rem 1.2rem 2.2rem;
           display: flex; flex-direction: column; }}
.lrows {{ flex: 1; display: flex; flex-direction: column; justify-content: center; }}
.ledger::before {{ content: ""; position: absolute; left: .75rem; top: 1rem; bottom: 1rem; width: 8px;
                   background: radial-gradient(circle, var(--ink) 3px, transparent 3.5px) 0 0 / 8px 16px repeat-y; opacity: .9; }}
.ledger h3 {{ font-size: 1.22rem; font-weight: 700; margin: 0; padding: 0; line-height: 1.2; }}
.ledger .sub {{ color: var(--muted); font-size: .84rem; margin: .35rem 0 1rem; max-width: 54ch; line-height: 1.45; }}
.lrow {{ display: grid; grid-template-columns: 7.2rem 1fr 4.4rem; align-items: center; gap: .9rem; padding: .62rem 0; border-top: 1px dashed var(--line); }}
.lrow:first-of-type {{ border-top: 0; }}
.lrow:hover .months .m {{ transform: translateY(-1px); }}
.lname {{ font-weight: 700; font-size: .92rem; line-height: 1.2; display: flex; gap: .5rem; align-items: flex-start; }}
.lname .sw {{ flex: none; width: .7rem; height: .7rem; border-radius: 3px; background: var(--c); margin-top: .25rem; }}
.lname small {{ display: block; color: var(--muted); font-weight: 500; font-size: .74rem; margin-top: .1rem; }}
.months {{ display: grid; grid-template-columns: repeat(12, 1fr); gap: 4px; }}
.m {{ height: 24px; border-radius: 5px; background: #E9EEF5; position: relative; overflow: hidden; transition: transform .2s; }}
.m i {{ position: absolute; inset: 0 auto 0 0; width: 0; background: var(--c); animation: fill .5s cubic-bezier(.3,.7,.3,1) forwards;
        animation-delay: calc(var(--r) * 140ms + var(--k) * 45ms); }}
@keyframes fill {{ to {{ width: var(--w); }} }}
.lval {{ text-align: right; font-family: {DISPLAY}; font-weight: 700; font-size: 1.3rem; letter-spacing: -0.02em; line-height: 1; }}
.lval small {{ display: block; font-family: {FONT}; font-weight: 500; color: var(--muted); font-size: .7rem; letter-spacing: 0; margin-top: .2rem; }}
.lval .more {{ color: var(--c); font-size: .72rem; font-family: {FONT}; font-weight: 700; display: block; }}
.lscale {{ display: grid; grid-template-columns: 7.2rem 1fr 4.4rem; gap: .9rem; margin-top: .25rem; font-size: .7rem; color: var(--muted); }}
.lscale span {{ display: flex; justify-content: space-between; }}

/* ---------- kepala bagian ---------- */
.sec {{ display: flex; flex-direction: column; gap: .3rem; margin: 2.4rem 0 1rem; }}
.sec h2 {{ font-size: clamp(1.3rem, 2vw, 1.6rem); font-weight: 700; margin: 0; padding: 0; }}
.sec p {{ color: var(--muted); margin: 0; font-size: .9rem; max-width: 60ch; }}

/* ---------- kartu segmen ---------- */
.seg {{ position: relative; background: #fff; border: 1px solid var(--line); border-radius: 22px; padding: 1.15rem 1.2rem 1rem; overflow: hidden; }}
.seg::before {{ content: ""; position: absolute; inset: 0 0 auto 0; height: 5px; background: var(--c); }}
.seg .top {{ display: flex; justify-content: space-between; align-items: center; gap: .5rem; }}
.seg .nm {{ font-family: {DISPLAY}; font-weight: 700; font-size: 1.18rem; letter-spacing: -0.02em; line-height: 1.15; }}
.seg .size {{ display: flex; align-items: baseline; gap: .4rem; margin: .7rem 0 .45rem; color: var(--muted); font-size: .82rem; }}
.seg .size b {{ font-family: {DISPLAY}; color: var(--ink); font-size: 1.9rem; font-weight: 700; letter-spacing: -0.03em; line-height: 1; }}
.seg .bar {{ height: 6px; border-radius: 99px; background: #EDF1F7; overflow: hidden; }}
.seg .bar i {{ display: block; height: 100%; background: var(--c); border-radius: 99px; }}
.seg .traits {{ display: flex; flex-wrap: wrap; gap: .3rem; margin-top: .8rem; min-height: 5.6rem; align-content: flex-start; }}
.seg .traits span {{ font-size: .74rem; background: color-mix(in srgb, var(--c) 10%, #fff); color: var(--ink); border-radius: 8px; padding: .2rem .5rem; }}
.stamp {{ flex: none; display: inline-flex; align-items: center; gap: .3rem; font-size: .72rem; font-weight: 700; border-radius: 999px;
          padding: .2rem .6rem; background: var(--p); color: var(--pt, #fff); white-space: nowrap; }}

/* ---------- temuan ---------- */
.finds {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0; background: #fff; border: 1px solid var(--line); border-radius: 22px; overflow: hidden; }}
.fd {{ display: grid; grid-template-columns: minmax(6.5rem, auto) 1fr; gap: 1.1rem; align-items: center; padding: 1.2rem 1.4rem; border-top: 1px solid var(--line); }}
.fd:nth-child(-n+2) {{ border-top: 0; }}
.fd:nth-child(even) {{ border-left: 1px solid var(--line); }}
.fd .k {{ font-family: {DISPLAY}; font-size: 2rem; font-weight: 750; color: var(--c); letter-spacing: -0.035em; line-height: 1; }}
.fd .k.word {{ font-size: 1.2rem; line-height: 1.15; letter-spacing: -0.02em; }}
.fd p {{ margin: 0; font-size: .9rem; line-height: 1.5; color: var(--ink); }}

/* ---------- matriks prioritas ---------- */
.matrix {{ display: grid; grid-template-columns: 1.4rem 1fr 1fr; grid-template-rows: auto auto 1.5rem; gap: .6rem; }}
.axis-y {{ grid-row: 1 / 3; writing-mode: vertical-rl; transform: rotate(180deg); text-align: center; font-size: .76rem; color: var(--muted); font-weight: 600; }}
.axis-x {{ grid-column: 2 / 4; text-align: center; font-size: .76rem; color: var(--muted); font-weight: 600; }}
.tile {{ border-radius: 18px; padding: 1rem 1.05rem; background: #fff; border: 1px dashed var(--line); min-height: 9.5rem; display: flex; flex-direction: column; }}
.tile.on {{ background: color-mix(in srgb, var(--c) 9%, #fff); border: 1px solid color-mix(in srgb, var(--c) 45%, #fff); }}
.tile .hd {{ display: flex; justify-content: space-between; align-items: center; gap: .4rem; }}
.tile .pr {{ font-family: {DISPLAY}; font-weight: 700; font-size: 1.05rem; }}
.tile .q {{ font-size: .72rem; color: var(--muted); }}
.tile .chips {{ margin: .7rem 0 .5rem; display: flex; flex-wrap: wrap; gap: .3rem; }}
.chip {{ display: inline-flex; align-items: center; gap: .35rem; background: #fff; color: var(--ink); border: 1px solid var(--line); border-radius: 999px;
         padding: .18rem .6rem .18rem .4rem; font-size: .8rem; font-weight: 700; }}
.chip::before {{ content: ""; width: .6rem; height: .6rem; border-radius: 3px; background: var(--s); }}
.chip.sel {{ border-color: var(--ink); box-shadow: 0 0 0 2px var(--ink) inset; }}
.chip span {{ color: var(--muted); font-weight: 500; }}
.tile .act {{ font-size: .8rem; line-height: 1.4; margin-top: auto; color: var(--ink); }}
.tile .empty {{ font-size: .8rem; color: #9AA7B8; margin: .7rem 0; }}

/* ---------- wafel 100 kotak ---------- */
.waffle-card {{ background: #fff; border: 1px solid var(--line); border-radius: 22px; padding: 1.2rem 1.3rem; height: 100%; }}
.waffle-card h3 {{ font-size: 1.1rem; margin: 0 0 .2rem; padding: 0; font-weight: 700; }}
.waffle-card .sub {{ color: var(--muted); font-size: .82rem; margin-bottom: 1rem; }}
.waffle {{ display: grid; grid-template-columns: repeat(10, 1fr); gap: 4px; max-width: 330px; }}
.waffle i {{ aspect-ratio: 1; border-radius: 4px; background: var(--c); }}
.waffle i.alt {{ background: repeating-linear-gradient(135deg, var(--c) 0 3px, color-mix(in srgb, var(--c) 55%, #fff) 3px 6px); }}
.wlegend {{ display: grid; gap: .55rem; font-size: .82rem; }}
.wlegend > div {{ display: grid; grid-template-columns: .8rem 1fr; gap: .1rem .55rem; align-items: center; padding-bottom: .5rem; border-bottom: 1px dashed var(--line); }}
.wlegend > div > div:last-child {{ grid-column: 2; }}
.wlegend > div > i {{ width: .8rem; height: .8rem; border-radius: 3px; background: var(--c); }}
.wlegend span {{ color: var(--muted); font-size: .76rem; }}
.wlegend b {{ font-weight: 700; }}
.wrap-waffle {{ display: grid; grid-template-columns: minmax(0, 250px) minmax(11rem, 1fr); gap: 1.4rem; align-items: start; }}

/* ---------- persona ---------- */
.persona {{ position: relative; border-radius: 24px; background: #fff; border: 1px solid var(--line); overflow: hidden; height: 100%;
            animation: swap .35s ease-out; }}
@keyframes swap {{ from {{ opacity: .3; transform: translateY(6px); }} to {{ opacity: 1; transform: none; }} }}
.persona .band {{ background: var(--c); color: #fff; padding: 1.2rem 1.4rem 1.1rem; position: relative; }}
.persona .band::after {{ content: ""; position: absolute; right: 1.2rem; top: 1rem; width: 4.5rem; height: 4.5rem; border-radius: 50%;
                         border: 2px dashed rgba(255,255,255,.45); }}
.persona h2 {{ color: #fff; font-size: clamp(1.7rem, 2.8vw, 2.3rem); font-weight: 750; margin: .55rem 0 .15rem; padding: 0; line-height: 1.05; }}
.persona .size {{ color: rgba(255,255,255,.85); font-size: .9rem; }}
.persona .body {{ padding: 1.1rem 1.4rem 1.3rem; }}
.persona .lbl {{ font-weight: 700; font-size: .86rem; margin-bottom: .45rem; }}
.persona .tags {{ display: flex; flex-wrap: wrap; gap: .35rem; }}
.persona .tags span {{ background: color-mix(in srgb, var(--c) 11%, #fff); border-radius: 8px; padding: .25rem .6rem; font-size: .82rem; }}
.persona .act {{ margin-top: 1rem; padding: .85rem 1rem; border-radius: 14px; background: var(--paper); font-size: .9rem; line-height: 1.55; border-left: 4px solid var(--p); }}
.facts {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .55rem; margin-top: 1rem; }}
.facts div {{ border: 1px solid var(--line); border-radius: 14px; padding: .6rem .75rem; font-size: .76rem; color: var(--muted); line-height: 1.3; }}
.facts b {{ display: block; color: var(--ink); font-family: {DISPLAY}; font-size: 1.15rem; font-weight: 700; letter-spacing: -0.02em; margin: .1rem 0; }}
.facts em {{ font-style: normal; font-weight: 700; font-size: .72rem; }}
.up, .down {{ color: var(--ink); }} .flat {{ color: var(--muted); }}

/* ---------- rapor model (cincin) ---------- */
.rings {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: .8rem; margin: .2rem 0 1.6rem; }}
.ring {{ background: #fff; border: 1px solid var(--line); border-radius: 20px; padding: 1rem; display: grid; grid-template-columns: 4.4rem 1fr; gap: .85rem; align-items: center; }}
.ring .dial {{ width: 4.4rem; height: 4.4rem; border-radius: 50%; display: grid; place-items: center;
               background: conic-gradient(var(--c) calc(var(--v) * 1%), #E9EEF5 0); position: relative; }}
.ring .dial::before {{ content: ""; position: absolute; inset: 7px; border-radius: 50%; background: #fff; }}
.ring .dial b {{ position: relative; font-family: {DISPLAY}; font-size: .95rem; font-weight: 700; }}
.ring .t {{ font-size: .82rem; color: var(--muted); line-height: 1.35; }}
.ring .t strong {{ display: block; color: var(--ink); font-size: .92rem; }}

/* ---------- hasil simulasi ---------- */
.result {{ border-radius: 24px; padding: 1.4rem 1.5rem; background: var(--c); color: var(--t); position: relative; overflow: hidden; animation: swap .35s ease-out; }}
.result .top {{ display: flex; justify-content: space-between; gap: 1rem; align-items: flex-start; }}
.result .lb {{ font-size: .84rem; opacity: .85; }}
.result .big {{ font-family: {DISPLAY}; font-size: clamp(1.9rem, 3vw, 2.6rem); font-weight: 750; line-height: 1.02; letter-spacing: -0.03em; margin: .25rem 0 .3rem; }}
.result .pr {{ font-weight: 700; }}
.result p {{ margin: .9rem 0 0; line-height: 1.55; color: inherit; max-width: 60ch; }}
.result .conf {{ flex: none; width: 5.2rem; height: 5.2rem; border-radius: 50%; display: grid; place-items: center; text-align: center;
                 background: conic-gradient(currentColor calc(var(--v) * 1%), rgba(255,255,255,.25) 0); position: relative; }}
.result .conf::before {{ content: ""; position: absolute; inset: 7px; border-radius: 50%; background: var(--c); }}
.result .conf b {{ position: relative; font-family: {DISPLAY}; font-size: 1.2rem; line-height: 1; }}
.result .conf small {{ display: block; font-size: .62rem; font-weight: 600; opacity: .85; }}

.badge {{ display: inline-flex; align-items: center; gap: .4rem; border-radius: 999px; padding: .3rem .8rem; font-size: .8rem; font-weight: 700;
          background: #FFF1D6; color: #7A4B00; border: 1px solid #F6D48D; }}
.note {{ color: var(--muted); font-size: .8rem; margin-top: .6rem; }}
.gate {{ display: grid; grid-template-columns: minmax(0, 1.1fr) minmax(0, 1fr); gap: 2rem; background: var(--ink); color: #fff;
         border-radius: 30px; padding: 2.4rem; margin: .5rem 0 1.4rem; }}
.gate h1 {{ color: #fff; font-size: clamp(1.8rem, 3.2vw, 2.7rem); font-weight: 750; line-height: 1.05; margin: .9rem 0 .8rem; padding: 0; }}
.gate p {{ color: #C8D6EA; line-height: 1.6; margin: 0; max-width: 52ch; }}
.gate ol {{ align-self: center; margin: 0; padding: 1.3rem 1.4rem 1.3rem 2.6rem; background: #FBFCFE; color: var(--ink); border-radius: 18px; line-height: 1.55; font-size: .92rem; }}
.gate li {{ margin: .35rem 0; }} .gate code {{ font-size: .82rem; }}
@media (max-width: 900px) {{ .gate {{ grid-template-columns: 1fr; padding: 1.5rem 1.2rem; }} }}
.foot {{ margin-top: 3rem; padding-top: 1.2rem; border-top: 1px solid var(--line); color: var(--muted); font-size: .8rem; display: flex;
         justify-content: space-between; gap: 1rem; flex-wrap: wrap; }}

/* ---------- komponen Streamlit ---------- */
[class*="st-key-card_"] {{ background: #fff; border: 1px solid var(--line) !important; border-radius: 22px !important; padding: .6rem .8rem .4rem; }}
[class*="st-key-segbox_"] button {{ border-radius: 12px; font-weight: 600; }}
[data-testid="stTabs"] button[role="tab"] p {{ font-weight: 600; }}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{ background: var(--gold); height: 3px; }}
[data-testid="stExpander"] details {{ border-radius: 18px; background: #fff; border-color: var(--line); }}
[data-testid="stDataFrame"] {{ border-radius: 14px; overflow: hidden; }}
div[data-testid="stSegmentedControl"] button[aria-checked="true"], div[data-testid="stButtonGroup"] button[aria-checked="true"] {{ font-weight: 700; }}

@media (max-width: 1100px) {{
  .hero {{ grid-template-columns: 1fr; padding: 2rem; }}
  .rings {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
}}
@media (max-width: 760px) {{
  .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
  .hero {{ padding: 1.5rem 1.2rem; border-radius: 24px; gap: 1.6rem; }}
  .stats {{ grid-template-columns: repeat(2, minmax(0, 1fr)); row-gap: 1.1rem; }}
  .stats div:nth-child(3) {{ border-left: 0; padding-left: 0; }}
  .ledger {{ padding: 1.2rem 1rem 1rem 1.8rem; }}
  .lrow, .lscale {{ grid-template-columns: 5.2rem 1fr 3.4rem; gap: .55rem; }}
  .months {{ gap: 2px; }} .m {{ height: 20px; border-radius: 4px; }}
  .lval {{ font-size: 1.05rem; }}
  .finds {{ grid-template-columns: 1fr; }}
  .fd {{ border-left: 0 !important; border-top: 1px solid var(--line) !important; }}
  .fd:first-child {{ border-top: 0 !important; }}
  .facts {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .rings {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .wrap-waffle {{ grid-template-columns: 1fr; }}
  .matrix {{ grid-template-columns: 1.2rem 1fr 1fr; gap: .4rem; }}
  .tile {{ padding: .8rem; min-height: 8rem; }} .tile .act, .tile .stamp {{ display: none; }}
  .fd {{ grid-template-columns: 1fr; gap: .4rem; }}
}}
@media (prefers-reduced-motion: reduce) {{
  .m i {{ animation: none; width: var(--w); }}
  .persona, .result {{ animation: none; }}
}}
</style>""", unsafe_allow_html=True)

# ======================================================================
# Data
# ======================================================================
def artefak_lengkap(folder):
    return bool(folder) and all(os.path.isfile(os.path.join(folder, f)) for f in ARTEFAK_WAJIB)

def buka_zip(data):
    """Ekstrak artefak.zip ke folder sementara milik sesi ini. Hanya file artefak yang dikenal yang diambil."""
    folder = os.path.join(tempfile.gettempdir(), "artefak_" + hashlib.sha256(data).hexdigest()[:16])
    os.makedirs(folder, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            nama = os.path.basename(info.filename)
            if nama in ARTEFAK_WAJIB and not info.is_dir():
                with z.open(info) as src, open(os.path.join(folder, nama), "wb") as dst:
                    dst.write(src.read())
    return folder

@st.cache_resource(show_spinner="Membuka artefak.zip dari repositori…")
def artefak_repo():
    """artefak.zip yang ikut di-commit (repositori private) dibuka otomatis saat dashboard dijalankan."""
    zp = os.path.join(APP_DIR, "artefak.zip")
    if not os.path.isfile(zp): return None
    try:
        folder = buka_zip(open(zp, "rb").read())
    except zipfile.BadZipFile:
        return None
    return folder if artefak_lengkap(folder) else None

if not artefak_lengkap(A):
    if artefak_repo():
        A = artefak_repo()
    elif artefak_lengkap(st.session_state.get("folder_artefak")):
        A = st.session_state["folder_artefak"]
    else:
        st.markdown("""<section class="gate"><div><div class="org" style="color:#A9BDD9;font-weight:600;font-size:.86rem">Bank BTN KC Pematang Siantar</div>
          <h1>Analisis Segmentasi dan Klasifikasi Profil Nasabah Pensiun</h1>
          <p>Dashboard membutuhkan hasil analisis (<b>artefak.zip</b>) agar bisa menampilkan segmen, prioritas, dan simulasi.
          File tersebut tidak disimpan di repositori publik karena memuat data nasabah, meskipun sudah memakai ID samaran.</p></div>
          <ol><li>Jalankan notebook di Google Colab atau <code>python latih_model.py DATASET_RAW_CORE_BANKING.xlsx</code>.</li>
          <li>Unduh <code>artefak.zip</code> yang dihasilkan.</li><li>Unggah file itu di bawah. Data hanya dipakai selama sesi ini.</li></ol></section>""",
                    unsafe_allow_html=True)
        up = st.file_uploader("Unggah artefak.zip", type=["zip"])
        if up is not None:
            try:
                folder = buka_zip(up.getvalue())
            except zipfile.BadZipFile:
                st.error("File ini bukan arsip ZIP yang valid. Unggah artefak.zip dari notebook atau latih_model.py.")
                st.stop()
            kurang = [f for f in ARTEFAK_WAJIB if not os.path.isfile(os.path.join(folder, f))]
            if kurang:
                st.error(f"Arsip belum lengkap. File berikut tidak ditemukan: {', '.join(kurang)}. Jalankan ulang notebook lalu unggah artefak.zip yang baru.")
            else:
                st.session_state["folder_artefak"] = folder
                st.rerun()
        st.stop()

@st.cache_data(show_spinner="Memuat hasil analisis…")
def muat(folder):
    r = lambda f, **k: pd.read_csv(f"{folder}/{f}", **k)
    return dict(df=r("data_segmen.csv"), k_eval=r("k_eval.csv"), ari=r("ari.csv"), profil=r("profil.csv", index_col=0),
                cent=r("centroid.csv", index_col=0), krit=r("kriteria_saw.csv", index_col=0), mdi=r("mdi.csv", index_col=0)["MDI"],
                perm=r("permutation.csv", index_col=0), cm=r("confusion.csv", index_col=0), rep=r("class_report.csv", index_col=0),
                meta=json.load(open(f"{folder}/meta.json")))
@st.cache_resource(show_spinner="Menyiapkan model Random Forest…")
def muat_model(folder):
    """Memuat model_rf.joblib. Bila model dibuat dengan versi scikit-learn lain, model disiapkan ulang dari
    data_segmen.csv dengan parameter terbaik dan pembagian data yang sama (test_size 0,2, stratified, random_state 42)."""
    import warnings, sklearn
    from sklearn.exceptions import InconsistentVersionWarning
    mt = json.load(open(f"{folder}/meta.json"))
    if mt.get("sklearn_version") in (None, sklearn.__version__):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", InconsistentVersionWarning)
            try:
                m = joblib.load(f"{folder}/model_rf.joblib")
                if not any(issubclass(x.category, InconsistentVersionWarning) for x in w):
                    return m, False
            except Exception:
                pass
    from sklearn.model_selection import train_test_split
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.pipeline import Pipeline
    from sklearn.ensemble import RandomForestClassifier
    d = pd.read_csv(f"{folder}/data_segmen.csv")
    X, y = d[mt["fitur_num"] + mt["fitur_kat"]], d["SEGMEN"]
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    bp = {k.replace("rf__", ""): (None if v in (None, "None") else v) for k, v in mt["best_params"].items()}
    prep = ColumnTransformer([("kat", OneHotEncoder(handle_unknown="ignore"), mt["fitur_kat"])], remainder="passthrough",
                             verbose_feature_names_out=False)
    rf = RandomForestClassifier(random_state=42, class_weight=mt.get("class_weight"), n_jobs=-1, **bp)
    return Pipeline([("prep", prep), ("rf", rf)]).fit(X_tr, y_tr), True

D = muat(A); meta = D["meta"]; df = D["df"].copy(); profil = D["profil"]
NAMA = {int(k): v for k, v in meta["nama_segmen"].items()}
nm = lambda s: NAMA.get(int(s), f"Segmen {s}")
SEGS = sorted(int(s) for s in df["SEGMEN"].unique())
df["NAMA_SEGMEN"] = df["SEGMEN"].map(nm)
URUT_SEG = [nm(s) for s in SEGS]
WARNA_SEG = dict(zip(URUT_SEG, PAL_SEG * 3)); WARNA_ID = {s: WARNA_SEG[nm(s)] for s in SEGS}
CO = {"NAMA_SEGMEN": URUT_SEG, "Segmen": URUT_SEG, "PRIORITAS": list(WARNA_PRI), "Prioritas": list(WARNA_PRI)}
ribu = lambda v: f"{v:,.0f}".replace(",", ".")
des = lambda v, d=1: f"{v:,.{d}f}".replace(",", "#").replace(".", ",").replace("#", ".")
rp = lambda v: "Rp" + (des(v / 1e6, 1) + " jt" if v >= 1e6 else ribu(v / 1e3) + " rb")
esc = html.escape

ARAH = {  # Tabel matriks prioritas pendekatan layanan (Bab III)
    ("Tinggi", "Tinggi"): ("Prioritas 1", "Pendekatan personal dan kunjungan langsung, pemutakhiran data kontak, serta penawaran produk simpanan atau pembiayaan yang sesuai kemampuan dan ketentuan yang berlaku."),
    ("Tinggi", "Rendah"): ("Prioritas 2", "Pemeliharaan hubungan melalui kanal yang sudah aktif (telepon, pesan singkat, atau mobile banking) dan penawaran produk secara tertarget."),
    ("Rendah", "Tinggi"): ("Prioritas 3", "Layanan dasar dan edukasi keamanan transaksi, pendampingan autentikasi berkala, pemutakhiran data, dan pertemuan kolektif pada hari pembayaran pensiun."),
    ("Rendah", "Rendah"): ("Prioritas 4", "Layanan standar dan komunikasi massal."),
}
RINGKAS = {"Prioritas 1": "Pendekatan personal dan kunjungan langsung", "Prioritas 2": "Pemeliharaan hubungan melalui kanal aktif",
           "Prioritas 3": "Edukasi dan pendampingan layanan dasar", "Prioritas 4": "Layanan standar dan komunikasi massal"}
KP = {"RATA_MUTASI_KREDIT": "Rata-rata mutasi kredit", "SALDO_MENGENDAP": "Saldo mengendap", "RASIO_SALDO_MUTASI": "Rasio saldo terhadap mutasi"}
KK = {"FREKUENSI_TRANSAKSI": "Frekuensi transaksi (kriteria cost)", "PROPORSI_TANPA_HP": "Proporsi tanpa nomor HP", "USIA": "Rata-rata usia"}
COST = {"FREKUENSI_TRANSAKSI"}
LABEL_VAR = {"USIA": "Usia", "SALDO_MENGENDAP": "Saldo mengendap", "RATA_MUTASI_KREDIT": "Rata-rata mutasi kredit",
             "LAMA_NASABAH": "Lama menjadi nasabah", "FREKUENSI_TRANSAKSI": "Frekuensi transaksi", "RASIO_SALDO_MUTASI": "Rasio saldo/mutasi",
             "JUMLAH_REKENING": "Jumlah rekening", "PUNYA_NO_HP": "Nomor HP tercatat", "JENIS_KELAMIN": "Jenis kelamin",
             "KELOMPOK_MITRA": "Kelompok mitra", "PRODUCT_CODE": "Kode produk", "NAMA_OUTLET": "Outlet", "INSTANSIPENYALUR": "Instansi penyalur",
             "PROPORSI_TANPA_HP": "Tanpa nomor HP"}
NUM_PROFIL = ["USIA", "SALDO_MENGENDAP", "RATA_MUTASI_KREDIT", "LAMA_NASABAH", "FREKUENSI_TRANSAKSI", "PROPORSI_TANPA_HP"]

# ---------------- state lintas halaman ----------------
for c in list(KP) + list(KK):
    st.session_state["w_" + c] = st.session_state.get("w_" + c, 1 / 3)
st.session_state["seg"] = st.session_state.get("seg", SEGS[0])

def saw(krit, bobot):
    """SAW: benefit r = x/max x, cost r = min x/x; V = Σ w r (Taherdoost, 2023)."""
    w = pd.Series(bobot, dtype=float); w = w / w.sum()
    r = pd.DataFrame({c: (krit[c].min() / krit[c]) if c in COST else (krit[c] / krit[c].max()) for c in w.index})
    return (r * w).sum(axis=1), r

def hitung_prioritas(wP, wK):
    VP, rP = saw(D["krit"], wP); VK, rK = saw(D["krit"], wK)
    mP, mK = VP.median(), VK.median()
    p = pd.DataFrame({"Segmen": [nm(s) for s in VP.index], "Skor P": VP.values, "Skor K": VK.values,
                      "Potensi": np.where(VP >= mP, "Tinggi", "Rendah"), "Keterlibatan": np.where(VK >= mK, "Tinggi", "Rendah")}, index=VP.index)
    p["Prioritas"] = [ARAH[(a, b)][0] for a, b in zip(p["Potensi"], p["Keterlibatan"])]
    p["Arah pendekatan layanan"] = [ARAH[(a, b)][1] for a, b in zip(p["Potensi"], p["Keterlibatan"])]
    p["Jumlah nasabah"] = profil["JUMLAH"].reindex(p.index).values
    return p, rP, rK, mP, mK

setara = {c: 1 / 3 for c in KP}, {c: 1 / 3 for c in KK}
prio_dasar = hitung_prioritas(*setara)[0]
wP = {c: st.session_state["w_" + c] for c in KP}; wK = {c: st.session_state["w_" + c] for c in KK}
if sum(wP.values()) == 0: wP = setara[0]
if sum(wK.values()) == 0: wK = setara[1]
prio, rP, rK, mP, mK = hitung_prioritas(wP, wK)
simulasi = any(abs(st.session_state["w_" + c] - 1 / 3) > 1e-9 for c in list(KP) + list(KK))
df["PRIORITAS"] = df["SEGMEN"].map(prio["Prioritas"])

def ciri(s):
    """Ciri menonjol berdasarkan peringkat antarsegmen (tertinggi/terendah), tanpa ambang buatan."""
    out = []
    lbl = lambda v: "proporsi tanpa nomor HP" if v == "PROPORSI_TANPA_HP" else LABEL_VAR[v][0].lower() + LABEL_VAR[v][1:]
    for v in ["SALDO_MENGENDAP", "RATA_MUTASI_KREDIT", "FREKUENSI_TRANSAKSI", "USIA", "LAMA_NASABAH", "PROPORSI_TANPA_HP"]:
        col = profil[v]
        if col.idxmax() == s: out.append(f"{lbl(v)} tertinggi")
        elif col.idxmin() == s: out.append(f"{lbl(v)} terendah")
    return out or ["tidak ada variabel yang tertinggi atau terendah antarsegmen"]

# ======================================================================
# Komponen
# ======================================================================
def card_chart(fig, key=None, select=False):
    with st.container(border=True, key=f"card_{key}"):
        return st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displaylogo": False, "responsive": True},
                               on_select="rerun" if select else "ignore", selection_mode="points")

def kepala(judul, lead):
    st.markdown(f'<header class="ph"><h1>{esc(judul)}</h1><p>{lead}</p></header>',
                unsafe_allow_html=True)

def bagian(judul, ket=""):
    st.markdown(f'<div class="sec"><h2>{esc(judul)}</h2>{f"<p>{ket}</p>" if ket else ""}</div>', unsafe_allow_html=True)

def stamp(pr, teks=None):
    return f'<span class="stamp" style="--p:{WARNA_PRI[pr]};--pt:{TEKS_PRI[pr]}">{esc(teks or pr)}</span>'

def pilih_segmen(key):
    """Pemilih segmen yang tersinkron di semua halaman."""
    v = st.segmented_control("Segmen", SEGS, format_func=nm, key=key, default=st.session_state["seg"], label_visibility="collapsed")
    if v is not None and v != st.session_state["seg"]:
        st.session_state["seg"] = v
    return st.session_state["seg"]

def tangkap_klik(ev):
    try:
        pts = ev.selection.points
        if pts:
            cd = pts[0]["customdata"]
            s = int(float(cd[0] if isinstance(cd, (list, tuple)) else cd.get("0", next(iter(cd.values())))))
            if s != st.session_state["seg"]:
                st.session_state["seg"] = s; st.rerun()
    except Exception:
        pass

def matrix_html(sorot=None):
    pos = [("Rendah", "Tinggi"), ("Tinggi", "Tinggi"), ("Rendah", "Rendah"), ("Tinggi", "Rendah")]
    tiles = []
    for p_, k_ in pos:
        pr = ARAH[(p_, k_)][0]; c = WARNA_PRI[pr]
        seg = prio[(prio["Potensi"] == p_) & (prio["Keterlibatan"] == k_)]
        chips = "".join(f'<span class="chip{" sel" if sorot == i else ""}" style="--s:{WARNA_ID[i]}">{esc(r["Segmen"])} <span>{ribu(r["Jumlah nasabah"])}</span></span>'
                        for i, r in seg.iterrows())
        isi = f'<div class="chips">{chips}</div>' if chips else '<div class="empty">Tidak ada segmen di kuadran ini</div>'
        tiles.append(f'<div class="tile{" on" if len(seg) else ""}" style="--c:{c}"><div class="hd"><span class="pr">{pr}</span>{stamp(pr, str(len(seg)) + " segmen") if len(seg) else ""}</div>'
                     f'<div class="q">Potensi {p_.lower()}, keterlibatan {k_.lower()}</div>{isi}<div class="act">{RINGKAS[pr]}</div></div>')
    return (f'<div class="matrix"><div class="axis-y">Kebutuhan keterlibatan, naik ke atas</div>{tiles[0]}{tiles[1]}'
            f'{tiles[2]}{tiles[3]}<div></div><div class="axis-x">Potensi bisnis, naik ke kanan</div></div>')

def buku_saldo():
    """Elemen khas: saldo mengendap dinyatakan sebagai jumlah bulan dana pensiun yang tertahan di rekening."""
    rows = []
    for r_, s in enumerate(SEGS):
        bulan = profil.loc[s, "SALDO_MENGENDAP"] / profil.loc[s, "RATA_MUTASI_KREDIT"]
        cells = "".join(f'<div class="m"><i style="--w:{max(0.0, min(1.0, bulan - k)) * 100:.0f}%;--k:{k};--r:{r_}"></i></div>' for k in range(12))
        lebih = f'<span class="more">+{des(bulan - 12, 1)} bln di luar buku</span>' if bulan > 12 else ""
        rows.append(f'<div class="lrow" style="--c:{WARNA_ID[s]}" title="{esc(nm(s))}: saldo rata-rata {rp(profil.loc[s, "SALDO_MENGENDAP"])}, '
                    f'mutasi kredit rata-rata {rp(profil.loc[s, "RATA_MUTASI_KREDIT"])} per bulan">'
                    f'<div class="lname"><span class="sw"></span><div>{esc(nm(s))}<small>{ribu(profil.loc[s, "JUMLAH"])} nasabah</small></div></div>'
                    f'<div class="months">{cells}</div><div class="lval">{des(bulan, 1)}<small>bulan</small>{lebih}</div></div>')
    return ('<div class="ledger"><h3>Berapa bulan dana pensiun yang tertahan di rekening?</h3>'
            '<div class="sub">Rata-rata saldo mengendap dibagi rata-rata mutasi kredit tiap segmen. Satu kotak adalah satu bulan dana pensiun yang masuk.</div>'
            + '<div class="lrows">' + "".join(rows) + '</div><div class="lscale"><div></div><span><span>1 bln</span><span>6 bln</span><span>12 bln</span></span><div></div></div></div>')

def wafel():
    """100 kotak = seluruh nasabah; dikelompokkan per prioritas lalu per segmen (pembulatan sisa terbesar)."""
    sz = df.groupby(["PRIORITAS", "SEGMEN"]).size().reset_index(name="n")
    sz["o"] = sz["PRIORITAS"].map({p: i for i, p in enumerate(WARNA_PRI)}); sz = sz.sort_values(["o", "SEGMEN"])
    raw = sz["n"] / sz["n"].sum() * 100; base = np.floor(raw).astype(int)
    sisa = 100 - base.sum(); base[(raw - base).sort_values(ascending=False).index[:sisa]] += 1
    sel, cells, leg = st.session_state["seg"], [], []
    for (i, r), k in zip(sz.iterrows(), base):
        c = WARNA_PRI[r["PRIORITAS"]]
        alt = " alt" if list(sz[sz["PRIORITAS"] == r["PRIORITAS"]]["SEGMEN"]).index(r["SEGMEN"]) % 2 else ""
        cells += [f'<i class="{alt.strip()}" style="--c:{c}" title="{esc(nm(r["SEGMEN"]))}, {r["PRIORITAS"]}"></i>'] * int(k)
        leg.append(f'<div style="--c:{c}"><i class="{alt.strip()}"></i><div><b>{esc(nm(r["SEGMEN"]))}</b> <span>{r["PRIORITAS"]}</span></div>'
                   f'<div><b>{ribu(r["n"])}</b> <span>({des(raw[i], 1)}%)</span></div></div>')
    return (f'<div class="waffle-card"><h3>Siapa yang dilayani lebih dulu</h3><div class="sub">Satu kotak mewakili 1% nasabah, '
            f'diwarnai menurut kategori prioritas.</div><div class="wrap-waffle"><div class="waffle">{"".join(cells)}</div>'
            f'<div class="wlegend">{"".join(leg)}</div></div></div>')

def kartu_segmen(s):
    pr = prio.loc[s, "Prioritas"]; pct = profil.loc[s, "PERSEN"]
    traits = "".join(f"<span>{esc(t)}</span>" for t in ciri(s)[:3])
    return (f'<div class="seg" style="--c:{WARNA_ID[s]}"><div class="top"><span class="nm">{esc(nm(s))}</span>{stamp(pr)}</div>'
            f'<div class="size"><b>{ribu(profil.loc[s, "JUMLAH"])}</b> nasabah, {des(pct)}%</div>'
            f'<div class="bar"><i style="width:{min(100, pct / profil["PERSEN"].max() * 100):.0f}%"></i></div>'
            f'<div class="traits">{traits}</div></div>')

def footer():
    st.markdown(f'<div class="foot"><span>Bank BTN KC Pematang Siantar. Data core banking per {esc(meta["tanggal_referensi"])}, '
                f'seluruh nasabah memakai ID samaran.</span><span>K-Means, Random Forest, dan SAW pada tahap deployment CRISP-DM</span></div>',
                unsafe_allow_html=True)
    if st.session_state.get("folder_artefak") == A:
        if st.button("Ganti file artefak", icon=":material/upload_file:", type="tertiary", key="ganti_artefak"):
            st.session_state.pop("folder_artefak"); st.rerun()

# ======================================================================
# Halaman
# ======================================================================
def ringkasan():
    urut = prio.sort_values(["Prioritas", "Skor P"], ascending=[True, False])
    top = urut.iloc[0]; segs_top = prio.loc[prio["Prioritas"] == top["Prioritas"]]
    judul = "Analisis Segmentasi dan Klasifikasi Profil Nasabah Pensiun"
    sub = (f"<b>{ribu(meta['n_nasabah'])} nasabah pensiun</b> terbagi ke dalam {meta['K']} segmen profil berdasarkan karakteristik demografis, keuangan, "
           f"dan perilaku transaksi. <b>{esc(' dan '.join(segs_top['Segmen']))}</b> ({ribu(segs_top['Jumlah nasabah'].sum())} nasabah) memiliki skor potensi bisnis "
           f"dan kebutuhan keterlibatan tertinggi relatif terhadap median antarsegmen, sehingga berada di {top['Prioritas'].lower()}.")
    st.markdown(f"""<section class="hero"><div class="hero-copy"><div class="org"><i></i>Bank BTN KC Pematang Siantar, data per {esc(meta['tanggal_referensi'])}</div>
      <h1>{esc(judul)}</h1><p class="lead">{sub}</p>
      <div class="stats"><div><b>{ribu(meta['n_nasabah'])}</b>nasabah pensiun</div><div><b>{meta['K']}</b>segmen profil</div>
      <div><b>{des(meta['silhouette'], 3)}</b>Silhouette K-Means</div><div><b>{des(meta['metrik']['f1_macro'], 3)}</b>F1-macro Random Forest</div></div></div>
      {buku_saldo()}</section>""", unsafe_allow_html=True)
    if simulasi:
        st.markdown('<span class="badge">Menampilkan hasil simulasi bobot, bukan bobot setara penelitian</span>', unsafe_allow_html=True)

    bagian("Kenali tiap segmen", "Buka profil untuk melihat sidik profil, sebaran, dan rekomendasi pendekatannya.")
    per_baris = 5 if len(SEGS) == 5 else min(4, len(SEGS))
    for i in range(0, len(SEGS), per_baris):
        cols = st.columns(per_baris, gap="small")
        for col, s in zip(cols, SEGS[i:i + per_baris]):
            with col, st.container(key=f"segbox_{s}"):
                st.markdown(kartu_segmen(s), unsafe_allow_html=True)
                if st.button("Buka profil", key=f"go_{s}", icon=":material/person_search:", width="stretch"):
                    st.session_state["seg"] = s
                    st.switch_page(HAL["profil"])

    besar = profil["JUMLAH"].idxmax(); tanpa = (1 - df["PUNYA_NO_HP"].mean()) * 100; hp_seg = profil["PROPORSI_TANPA_HP"].idxmax()
    top_var = LABEL_VAR.get(D["perm"].index[0], D["perm"].index[0])
    kartu = [
        (f"{des(profil.loc[besar, 'PERSEN'])}%", f"nasabah berada di <b>{esc(nm(besar))}</b>, segmen terbesar, yang termasuk {prio.loc[besar, 'Prioritas'].lower()}.", WARNA_ID[besar], ""),
        (f"{des(tanpa)}%", f"nasabah tidak memiliki nomor HP tercatat. Proporsi tertinggi ada di <b>{esc(nm(hp_seg))}</b> ({des(profil.loc[hp_seg, 'PROPORSI_TANPA_HP'] * 100)}%).", WARNA_PRI["Prioritas 1"], ""),
        (esc(top_var), "adalah variabel yang paling menentukan segmen menurut <i>permutation importance</i>.", BLUE, " word"),
        (des(meta["metrik"]["f1_macro"], 3), "F1-macro Random Forest pada data uji. Segmen dapat dikenali kembali secara konsisten dari profil nasabah.", "#0F9D8A", ""),
    ]
    bagian("Temuan utama")
    st.markdown('<div class="finds">' + "".join(f'<div class="fd" style="--c:{c}"><div class="k{w}">{k}</div><p>{t}</p></div>' for k, t, c, w in kartu)
                + "</div>", unsafe_allow_html=True)

    bagian("Matriks prioritas pendekatan layanan", "Skor SAW di atas atau sama dengan median antarsegmen masuk kategori tinggi.")
    a, b = st.columns([1.1, 1], gap="medium")
    with a:
        st.markdown(matrix_html(st.session_state["seg"]), unsafe_allow_html=True)
    with b:
        st.markdown(wafel(), unsafe_allow_html=True)

    ct = pd.crosstab(df["NAMA_OUTLET"], df["PRIORITAS"]).reindex(columns=[p for p in WARNA_PRI if p in set(df["PRIORITAS"])])
    ct = ct.loc[ct.sum(axis=1).sort_values().index]
    f = go.Figure()
    for p_ in ct.columns:
        f.add_trace(go.Bar(y=ct.index, x=ct[p_], name=p_, orientation="h", marker=dict(color=WARNA_PRI[p_], line=dict(color="#fff", width=1)),
                           hovertemplate="%{y}<br>" + p_ + ": %{x:,} nasabah<extra></extra>"))
    f.update_layout(barmode="stack", title="Sebaran prioritas di setiap outlet", height=max(300, 90 + 46 * len(ct)), bargap=.35,
                    xaxis_title="", yaxis_title="", legend=dict(orientation="h", y=-0.12, yanchor="top"), margin=dict(b=80))
    st.write("")
    card_chart(f, key="outlet")
    footer()

def profil_segmen():
    kepala("Profil segmen", "Pilih segmen, lalu bandingkan dengan segmen lain atau rata-rata semua nasabah. "
           "Pilihan segmen ikut terbawa ke halaman lain, dan titik pada peta sebaran juga bisa diklik.")
    a, b = st.columns([2.2, 1], gap="medium", vertical_alignment="bottom")
    with a:
        s = pilih_segmen("seg_profil")
    opsi_b = ["semua"] + [t for t in SEGS if t != s]
    with b:
        banding = st.selectbox("Bandingkan dengan", opsi_b, format_func=lambda v: "Rata-rata semua nasabah" if v == "semua" else nm(v))
    pr = prio.loc[s, "Prioritas"]; c = WARNA_ID[s]

    ref = (pd.Series({v: df[v].mean() for v in NUM_PROFIL if v != "PROPORSI_TANPA_HP"} | {"PROPORSI_TANPA_HP": 1 - df["PUNYA_NO_HP"].mean()})
           if banding == "semua" else profil.loc[banding, NUM_PROFIL])
    nama_ref = "rata-rata" if banding == "semua" else nm(banding)

    def delta(v, val, refv):
        if v in ("USIA", "LAMA_NASABAH"): d = val - refv; teks = f"{'+' if d >= 0 else '−'}{des(abs(d))} th"
        elif v == "PROPORSI_TANPA_HP": d = (val - refv) * 100; teks = f"{'+' if d >= 0 else '−'}{des(abs(d))} poin"
        else: d = (val / refv - 1) * 100 if refv else 0; teks = f"{'+' if d >= 0 else '−'}{des(abs(d), 0)}%"
        kls = "flat" if abs(d) < 0.5 else ("up" if d > 0 else "down")
        panah = "" if kls == "flat" else ("▲ " if d > 0 else "▼ ")
        return f'<em class="{kls}">{panah}{teks} vs {esc(nama_ref)}</em>'

    fakta = [("Rata-rata usia", f"{des(profil.loc[s, 'USIA'])} th", "USIA"), ("Saldo mengendap", rp(profil.loc[s, "SALDO_MENGENDAP"]), "SALDO_MENGENDAP"),
             ("Mutasi kredit", rp(profil.loc[s, "RATA_MUTASI_KREDIT"]), "RATA_MUTASI_KREDIT"),
             ("Transaksi per bulan", des(profil.loc[s, "FREKUENSI_TRANSAKSI"]), "FREKUENSI_TRANSAKSI"),
             ("Lama menjadi nasabah", f"{des(profil.loc[s, 'LAMA_NASABAH'])} th", "LAMA_NASABAH"),
             ("Tanpa nomor HP", f"{des(profil.loc[s, 'PROPORSI_TANPA_HP'] * 100)}%", "PROPORSI_TANPA_HP")]
    a, b = st.columns([1, 1.1], gap="medium")
    with a:
        st.markdown(f"""<div class="persona" style="--c:{c};--p:{WARNA_PRI[pr]}"><div class="band">{stamp(pr)}<h2>{esc(nm(s))}</h2>
          <div class="size">{ribu(profil.loc[s, 'JUMLAH'])} nasabah, {des(profil.loc[s, 'PERSEN'])}% dari seluruh nasabah</div></div>
          <div class="body"><div class="lbl">Ciri menonjol</div><div class="tags">{''.join(f'<span>{esc(x)}</span>' for x in ciri(s))}</div>
          <div class="facts">{''.join(f'<div>{k}<b>{v}</b>{delta(var, profil.loc[s, var], ref[var])}</div>' for k, v, var in fakta)}</div>
          <div class="act"><b>Arah pendekatan layanan.</b> {esc(prio.loc[s, 'Arah pendekatan layanan'])}</div></div></div>""", unsafe_allow_html=True)
    with b:
        norm = profil[NUM_PROFIL].copy()
        lo, hi = norm.min(), norm.max(); rng_ = (hi - lo).replace(0, 1)
        norm = (norm - lo) / rng_
        lab = ["Usia", "Saldo", "Mutasi kredit", "Lama nasabah", "Transaksi", "Tanpa no. HP"]
        f = go.Figure()
        for t in SEGS:
            if t in (s, banding): continue
            f.add_trace(go.Scatterpolar(r=list(norm.loc[t]) + [norm.loc[t].iloc[0]], theta=lab + [lab[0]], name=nm(t), showlegend=False,
                                        line=dict(color="#C3CDDB", width=1), hovertemplate="%{theta}: %{r:.2f}<extra>" + nm(t) + "</extra>"))
        rv = ((ref - lo) / rng_).clip(-0.1, 1.1)
        f.add_trace(go.Scatterpolar(r=list(rv) + [rv.iloc[0]], theta=lab + [lab[0]], name=("Rata-rata semua" if banding == "semua" else nm(banding)),
                                    line=dict(color=INK if banding == "semua" else WARNA_ID[banding], width=2, dash="dash"),
                                    hovertemplate="%{theta}: %{r:.2f}<extra></extra>"))
        f.add_trace(go.Scatterpolar(r=list(norm.loc[s]) + [norm.loc[s].iloc[0]], theta=lab + [lab[0]], name=nm(s), fill="toself",
                                    fillcolor=c, opacity=.85, line=dict(color=c, width=3), hovertemplate="%{theta}: %{r:.2f}<extra>" + nm(s) + "</extra>"))
        f.update_layout(title="Sidik profil (0 = terendah, 1 = tertinggi antarsegmen)", height=520, margin=dict(l=95, r=95, t=90, b=30),
                        legend=dict(y=1.06), polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[0, 1.1], showticklabels=False, gridcolor="#E3E9F2", linecolor="#E3E9F2"),
                                                       angularaxis=dict(gridcolor="#E3E9F2", linecolor=LINE, tickfont=dict(size=12, color=INK))))
        card_chart(f, key="radar")

    st.write("")
    t1, t2, t3 = st.tabs([":material/scatter_plot: Peta sebaran", ":material/compare_arrows: Bandingkan variabel", ":material/timeline: Jelajah multivariabel"])
    with t1:
        smp = pd.concat([g.sample(min(len(g), 900), random_state=0) for _, g in df.groupby("SEGMEN")])
        f = go.Figure()
        for t in SEGS:
            g = smp[smp["SEGMEN"] == t]
            f.add_trace(go.Scattergl(x=g["PC1"], y=g["PC2"], mode="markers", name=nm(t), customdata=np.c_[g["SEGMEN"], g["USIA"], g["SALDO_MENGENDAP"]],
                                     marker=dict(size=7 if t == s else 5, color=WARNA_ID[t], opacity=.85 if t == s else .18,
                                                 line=dict(width=.5 if t == s else 0, color="#fff")),
                                     hovertemplate="<b>%{fullData.name}</b><br>Usia %{customdata[1]:.0f} th<br>Saldo Rp%{customdata[2]:,.0f}<extra></extra>"))
        cen = smp.groupby("SEGMEN")[["PC1", "PC2"]].median()
        f.add_trace(go.Scatter(x=cen["PC1"], y=cen["PC2"], mode="text", text=[nm(t) for t in cen.index], showlegend=False, hoverinfo="skip",
                               textfont=dict(family=DISPLAY, size=14, color=INK)))
        f.update_layout(title="Peta segmen pada dua komponen utama (PCA). Klik titik untuk memilih segmen", height=500,
                        xaxis_title="Komponen 1", yaxis_title="Komponen 2", dragmode="pan")
        tangkap_klik(card_chart(f, key="pca", select=True))
    with t2:
        x, y = st.columns([1, 2.4], gap="medium")
        var = x.radio("Variabel", ["USIA", "SALDO_MENGENDAP", "RATA_MUTASI_KREDIT", "LAMA_NASABAH", "FREKUENSI_TRANSAKSI", "RASIO_SALDO_MUTASI"],
                      format_func=LABEL_VAR.get)
        kat = x.selectbox("Komposisi kategorikal", ["KELOMPOK_MITRA", "PRODUCT_CODE", "JENIS_KELAMIN", "NAMA_OUTLET", "INSTANSIPENYALUR"],
                          format_func=LABEL_VAR.get)
        with y:
            f = go.Figure()
            for t in SEGS:
                f.add_trace(go.Violin(x=[nm(t)] * int((df["SEGMEN"] == t).sum()), y=df.loc[df["SEGMEN"] == t, var], name=nm(t),
                                      line_color=WARNA_ID[t], fillcolor=WARNA_ID[t], opacity=1 if t == s else .45, box_visible=True,
                                      meanline_visible=True, points=False, box=dict(fillcolor="#fff", line=dict(color=INK, width=1))))
            if var in ("SALDO_MENGENDAP", "RASIO_SALDO_MUTASI"): f.update_yaxes(type="log")
            card_chart(f.update_layout(title=f"Sebaran {LABEL_VAR[var].lower()} per segmen", showlegend=False, xaxis_title="", yaxis_title="",
                                       height=380), key="violin")
            comp = pd.crosstab(df["NAMA_SEGMEN"], df[kat].astype(str), normalize="index").mul(100).reset_index().melt(id_vars="NAMA_SEGMEN")
            seq = ["#0F2744", "#1452CC", "#5B8DEF", "#9DBCF5", "#F5A524", "#F7C873", "#94A3B8", "#C9D3E0"]
            card_chart(px.bar(comp, y="NAMA_SEGMEN", x="value", color=kat, orientation="h", category_orders=CO, color_discrete_sequence=seq,
                              title=f"Komposisi {LABEL_VAR[kat].lower()} (%)").update_traces(marker_line_color="#fff", marker_line_width=1)
                       .update_layout(xaxis_title="%", yaxis_title="", height=max(260, 140 + 40 * len(SEGS)), bargap=.3), key="komp")
    with t3:
        st.caption("Seret pada sumbu mana pun untuk menyaring rentang nilai. Garis yang tersisa menunjukkan nasabah yang memenuhi semua saringan.")
        smp = df.sample(min(len(df), 2500), random_state=1)
        dims = [dict(label=LABEL_VAR[v], values=np.log10(smp[v]) if v == "SALDO_MENGENDAP" else smp[v]) for v in
                ["USIA", "SALDO_MENGENDAP", "RATA_MUTASI_KREDIT", "LAMA_NASABAH", "FREKUENSI_TRANSAKSI"]]
        dims[1]["label"] = "Saldo (log10)"
        dims.append(dict(label="Segmen", values=smp["SEGMEN"], tickvals=SEGS, ticktext=URUT_SEG))
        cs = [[i / max(1, len(SEGS) - 1), WARNA_ID[t]] for i, t in enumerate(SEGS)]
        f = go.Figure(go.Parcoords(line=dict(color=smp["SEGMEN"], colorscale=cs, cmin=min(SEGS), cmax=max(SEGS)), dimensions=dims,
                                   labelfont=dict(size=12, family=DISPLAY), tickfont=dict(size=10), rangefont=dict(size=9)))
        card_chart(f.update_layout(title="Koordinat paralel, sampel 2.500 nasabah", height=470, margin=dict(l=60, r=60, t=100, b=30)), key="parcoords")

    with st.expander("Penentuan jumlah segmen: Elbow, Silhouette, Davies-Bouldin, dan stabilitas ARI", icon=":material/rule:"):
        ke = D["k_eval"]; cols = st.columns(3)
        for col, m, t in zip(cols, ["WCSS", "Silhouette", "DBI"], ["Elbow (WCSS)", "Silhouette, makin tinggi makin baik", "Davies-Bouldin, makin rendah makin baik"]):
            f = px.line(ke, x="k", y=m, markers=True, title=t).update_traces(line_color=BLUE, line_width=3, marker_size=9,
                                                                             marker=dict(line=dict(color="#fff", width=2)))
            f.add_vline(x=meta["K"], line_dash="dot", line_color=GOLD, line_width=2, annotation_text=f"k = {meta['K']}")
            with col: card_chart(f.update_layout(height=300), key="k_" + m)
        x, y = st.columns(2); x.dataframe(ke.round(4), hide_index=True, width="stretch"); y.dataframe(D["ari"].round(4), hide_index=True, width="stretch")
    footer()

def variabel_penentu():
    kepala("Variabel penentu segmen", "Random Forest dipakai untuk menganalisis seberapa konsisten segmen dapat dikenali dari profil nasabah, "
           "dan variabel mana yang paling menentukan.")
    m = meta["metrik"]
    cin = [("Akurasi", m["accuracy"], "data uji"), ("Presisi", m["precision_macro"], "rata-rata macro"), ("Recall", m["recall_macro"], "rata-rata macro"),
           ("F1-macro", m["f1_macro"], "data uji"), ("F1-macro CV", m["f1_macro_cv"], "validasi silang 5-fold")]
    st.markdown('<div class="rings">' + "".join(
        f'<div class="ring" style="--v:{v * 100:.1f};--c:{GOLD if i == 3 else BLUE}"><div class="dial"><b>{des(v * 100, 1)}%</b></div>'
        f'<div class="t"><strong>{k}</strong>{t}<br><span class="num">{des(v, 4)}</span></div></div>' for i, (k, v, t) in enumerate(cin)) + "</div>",
        unsafe_allow_html=True)
    a, b = st.columns([1.2, 1], gap="medium")
    pm = D["perm"].copy(); pm.index = [LABEL_VAR.get(i, i) for i in pm.index]; pm = pm.sort_values("mean")
    with a:
        warna = [BLUE if i >= len(pm) - 3 else "#B9CCEC" for i in range(len(pm))]
        f = go.Figure(go.Bar(x=pm["mean"], y=pm.index, orientation="h", error_x=dict(type="data", array=pm["std"], color=MUTED, thickness=1.2),
                             marker=dict(color=warna), text=[des(v, 3) if v > 0.005 else "" for v in pm["mean"]], textposition="inside", insidetextanchor="end",
                             textfont=dict(color="#fff", size=11), cliponaxis=False,
                             hovertemplate="%{y}: F1 turun %{x:.3f}<extra></extra>"))
        card_chart(f.update_layout(title="Permutation importance: penurunan F1-macro saat variabel diacak", height=480,
                                   xaxis_title="Penurunan F1-macro", yaxis_title=""), key="perm")
    with b:
        mdi = D["mdi"].head(12).sort_values()
        mdi.index = [(lambda t: t if len(t) <= 28 else t[:27] + "…")(next((LABEL_VAR[k] + ": " + i[len(k) + 1:].title() for k in LABEL_VAR if i.startswith(k + "_")), LABEL_VAR.get(i, i))) for i in mdi.index]
        f = go.Figure(go.Bar(x=mdi.values, y=mdi.index, orientation="h", marker=dict(color=[GOLD if i >= len(mdi) - 3 else "#F8D99B" for i in range(len(mdi))]),
                             hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        card_chart(f.update_layout(title="Mean Decrease in Impurity (12 teratas)", height=480, xaxis_title="MDI", yaxis_title=""), key="mdi")
    a, b = st.columns([1, 1], gap="medium")
    cm = D["cm"]; lab = [nm(x) for x in cm.index]
    with a:
        z = cm.values / cm.values.sum(axis=1, keepdims=True)
        f = go.Figure(go.Heatmap(z=z, x=lab, y=lab, text=cm.values, texttemplate="%{text}", colorscale=[[0, "#FFFFFF"], [.5, "#9DBCF5"], [1, INK]],
                                 hovertemplate="Aktual %{y}<br>Prediksi %{x}<br>%{text} nasabah<extra></extra>", showscale=False, xgap=3, ygap=3,
                                 textfont=dict(family=DISPLAY, size=14)))
        card_chart(f.update_layout(title="Confusion matrix (warna = proporsi per baris)", height=420, xaxis_title="Prediksi",
                                   yaxis_title="Aktual", yaxis_autorange="reversed", xaxis_showgrid=False, yaxis_showgrid=False), key="cm")
    with b:
        with st.container(border=True, key="card_rep"):
            rep = D["rep"].copy(); rep.index = [nm(i) if str(i).isdigit() else i for i in rep.index]
            st.markdown("#### Classification report")
            st.dataframe(rep.style.format(precision=3).background_gradient(cmap="Blues", subset=["f1-score"], vmin=0, vmax=1), width="stretch")
            st.caption("Parameter terbaik: " + ", ".join(f"{k.replace('rf__', '')} = {v}" for k, v in meta["best_params"].items()))
    st.info("Label segmen berasal dari fitur numerik yang juga menjadi masukan model. Kinerja tinggi berarti segmen terpisah jelas "
            "dan dapat dikenali kembali secara konsisten, bukan kemampuan meramal perilaku nasabah.", icon=":material/info:")
    footer()

def prioritas():
    kepala("Prioritas layanan", "Skor potensi bisnis (P) dan kebutuhan keterlibatan (K) dihitung dengan SAW dari rata-rata kriteria tiap segmen. "
           "Skor yang sama dengan atau di atas median antarsegmen masuk kategori tinggi. Klik gelembung segmen untuk melihat rinciannya.")
    top = st.columns([1, 1, 2.2], vertical_alignment="center")
    with top[0].popover("Simulasi bobot kriteria", icon=":material/tune:", width="stretch"):
        st.caption("Hasil penelitian memakai bobot setara. Slider ini hanya untuk simulasi kepekaan prioritas terhadap perubahan bobot.")
        st.markdown("**Potensi bisnis**")
        for c_, l_ in KP.items(): st.slider(l_, 0.0, 1.0, step=0.05, key="w_" + c_)
        st.markdown("**Kebutuhan keterlibatan**")
        for c_, l_ in KK.items(): st.slider(l_, 0.0, 1.0, step=0.05, key="w_" + c_)
    if top[1].button("Kembalikan bobot setara", icon=":material/restart_alt:", disabled=not simulasi, width="stretch"):
        for c_ in list(KP) + list(KK): st.session_state["w_" + c_] = 1 / 3
        st.rerun()
    if simulasi:
        berubah = [nm(s) for s in prio.index if prio.loc[s, "Prioritas"] != prio_dasar.loc[s, "Prioritas"]]
        top[2].markdown('<span class="badge">' + (f"Simulasi: prioritas berubah untuk {esc(', '.join(berubah))}" if berubah
                        else "Simulasi: prioritas semua segmen sama dengan bobot setara") + "</span>", unsafe_allow_html=True)
    else:
        top[2].markdown('<span class="note">Bobot setara penelitian sedang dipakai.</span>', unsafe_allow_html=True)

    a, b = st.columns([1.25, 1], gap="medium")
    with a:
        s_sel = st.session_state["seg"]
        f = go.Figure()
        xr = prio["Skor P"].max() - prio["Skor P"].min(); yr = prio["Skor K"].max() - prio["Skor K"].min()
        x0, x1 = prio["Skor P"].min() - .18 * xr - .03, prio["Skor P"].max() + .18 * xr + .03
        y0, y1 = prio["Skor K"].min() - .18 * yr - .02, prio["Skor K"].max() + .32 * yr + .02
        for (px0, px1, py0, py1, pr_) in [(mP, x1, mK, y1, "Prioritas 1"), (mP, x1, y0, mK, "Prioritas 2"), (x0, mP, mK, y1, "Prioritas 3"), (x0, mP, y0, mK, "Prioritas 4")]:
            f.add_shape(type="rect", x0=px0, x1=px1, y0=py0, y1=py1, fillcolor=WARNA_PRI[pr_], opacity=.07, line_width=0, layer="below")
            f.add_annotation(x=px1 if px0 == mP else px0, y=py1 if py0 == mK else py0, text=pr_, showarrow=False,
                             xanchor="right" if px0 == mP else "left", yanchor="top" if py0 == mK else "bottom",
                             font=dict(family=DISPLAY, size=13, color=WARNA_PRI[pr_] if pr_ != "Prioritas 4" else MUTED), xshift=-8 if px0 == mP else 8,
                             yshift=-6 if py0 == mK else 6)
        uk = 26 + 44 * np.sqrt(prio["Jumlah nasabah"] / prio["Jumlah nasabah"].max())
        if simulasi:
            f.add_trace(go.Scatter(x=prio_dasar["Skor P"], y=prio_dasar["Skor K"], mode="markers", name="Posisi bobot setara",
                                   marker=dict(symbol="circle-open", size=uk, color=MUTED, line=dict(width=1.5, dash="dot")), hoverinfo="skip"))
        for p_, g_ in prio.assign(_uk=uk).groupby("Prioritas"):
            f.add_trace(go.Scatter(x=g_["Skor P"], y=g_["Skor K"], mode="markers+text", name=p_, text=g_["Segmen"], textposition="top center",
                                   textfont=dict(family=DISPLAY, size=13, color=INK), customdata=np.c_[g_.index, g_["Jumlah nasabah"]],
                                   marker=dict(size=g_["_uk"], color=[WARNA_ID[i] for i in g_.index], opacity=.95,
                                               line=dict(width=[5 if i == s_sel else 2 for i in g_.index], color=[INK if i == s_sel else "#fff" for i in g_.index])),
                                   hovertemplate="<b>%{text}</b><br>P %{x:.3f}, K %{y:.3f}<br>%{customdata[1]:,} nasabah<extra>" + p_ + "</extra>"))
        f.add_vline(x=mP, line_dash="dot", line_color=MUTED, annotation_text="median P", annotation_position="bottom right", annotation_font_size=11)
        f.add_hline(y=mK, line_dash="dot", line_color=MUTED, annotation_text="median K", annotation_position="bottom left", annotation_font_size=11)
        f.update_xaxes(range=[x0, x1], showgrid=False); f.update_yaxes(range=[y0, y1], showgrid=False)
        f.update_layout(title="Posisi segmen pada matriks (warna gelembung = segmen)", height=520, showlegend=simulasi,
                        legend=dict(orientation="h", y=-0.15, yanchor="top"), margin=dict(b=60),
                        xaxis_title="Skor potensi bisnis (P)", yaxis_title="Skor kebutuhan keterlibatan (K)")
        tangkap_klik(card_chart(f, key="mat", select=True))
    with b:
        s = pilih_segmen("seg_prio"); pr = prio.loc[s, "Prioritas"]
        st.markdown(f"""<div class="persona" style="--c:{WARNA_ID[s]};--p:{WARNA_PRI[pr]};height:auto"><div class="band">{stamp(pr)}<h2>{esc(nm(s))}</h2>
          <div class="size">{ribu(prio.loc[s, 'Jumlah nasabah'])} nasabah. Skor P {des(prio.loc[s, 'Skor P'], 3)}, skor K {des(prio.loc[s, 'Skor K'], 3)}</div></div>
          <div class="body" style="padding-top:.2rem"><div class="act">{esc(prio.loc[s, 'Arah pendekatan layanan'])}</div></div></div>""", unsafe_allow_html=True)
        st.write("")
        kontrib = pd.DataFrame({"Kriteria": [KP[c] for c in KP] + [KK[c] for c in KK],
                                "Dimensi": ["Potensi bisnis"] * 3 + ["Kebutuhan keterlibatan"] * 3,
                                "Kontribusi": [rP.loc[s, c] * wP[c] / sum(wP.values()) for c in KP] + [rK.loc[s, c] * wK[c] / sum(wK.values()) for c in KK]})
        f = px.bar(kontrib, x="Kontribusi", y="Kriteria", color="Dimensi", orientation="h", text_auto=".3f",
                   color_discrete_map={"Potensi bisnis": BLUE, "Kebutuhan keterlibatan": GOLD}, title="Asal skor: kontribusi tiap kriteria (w × r)")
        card_chart(f.update_traces(textfont_size=11).update_layout(height=320, yaxis_title="", xaxis_title="", bargap=.3,
                                                                   legend=dict(orientation="h", y=-0.15, yanchor="top", title_text=""), margin=dict(b=50)), key="kontrib")

    bagian("Ringkasan prioritas")
    tb = prio.sort_values("Prioritas")[["Segmen", "Prioritas", "Skor P", "Skor K", "Jumlah nasabah", "Arah pendekatan layanan"]]
    st.dataframe(tb, hide_index=True, width="stretch", column_config={
        "Skor P": st.column_config.ProgressColumn("Skor P", min_value=0, max_value=1, format="%.3f"),
        "Skor K": st.column_config.ProgressColumn("Skor K", min_value=0, max_value=1, format="%.3f"),
        "Jumlah nasabah": st.column_config.NumberColumn(format="%d"),
        "Arah pendekatan layanan": st.column_config.TextColumn(width="large")})
    with st.expander("Nilai kriteria dan nilai ternormalisasi", icon=":material/calculate:"):
        kr = D["krit"].copy(); kr.index = [nm(x) for x in kr.index]
        st.dataframe(kr.rename(columns=LABEL_VAR).style.format(precision=3, thousands="."), width="stretch")
        x, y = st.columns(2); rp_, rk_ = rP.copy(), rK.copy(); rp_.index = rk_.index = kr.index
        x.markdown("Ternormalisasi, potensi bisnis"); x.dataframe(rp_.rename(columns=LABEL_VAR).style.format(precision=3), width="stretch")
        y.markdown("Ternormalisasi, kebutuhan keterlibatan"); y.dataframe(rk_.rename(columns=LABEL_VAR).style.format(precision=3), width="stretch")

    bagian("Rincian nasabah per prioritas", "Saring daftar lalu unduh untuk tindak lanjut di outlet.")
    a, b, c = st.columns([1.3, 1.2, 1])
    opsi = [p for p in WARNA_PRI if p in set(df["PRIORITAS"])]
    pil_p = a.pills("Prioritas", opsi, selection_mode="multi", default=opsi[:1])
    pil_o = b.multiselect("Outlet", sorted(df["NAMA_OUTLET"].unique()), placeholder="Semua outlet")
    hp = c.segmented_control("Nomor HP", ["Semua", "Tercatat", "Belum tercatat"], default="Semua")
    q = df[df["PRIORITAS"].isin(pil_p or opsi)]
    if pil_o: q = q[q["NAMA_OUTLET"].isin(pil_o)]
    if hp and hp != "Semua": q = q[q["PUNYA_NO_HP"] == (1 if hp == "Tercatat" else 0)]
    kol = ["ID_NASABAH", "NAMA_SEGMEN", "PRIORITAS", "NAMA_OUTLET", "USIA", "SALDO_MENGENDAP", "RATA_MUTASI_KREDIT",
           "FREKUENSI_TRANSAKSI", "PUNYA_NO_HP", "KELOMPOK_MITRA", "PRODUCT_CODE"]
    x, y = st.columns([3, 1], vertical_alignment="center")
    x.markdown(f'<span style="font-family:{DISPLAY};font-size:1.5rem;font-weight:700">{ribu(len(q))}</span> '
               f'<span class="note">nasabah sesuai saringan</span>', unsafe_allow_html=True)
    y.download_button("Unduh daftar (CSV)", q[kol].to_csv(index=False).encode(), "daftar_prioritas.csv", "text/csv",
                      icon=":material/download:", width="stretch", type="primary")
    st.dataframe(q[kol].round(1), hide_index=True, width="stretch", height=360, column_config={
        "ID_NASABAH": "ID nasabah", "NAMA_SEGMEN": "Segmen", "PRIORITAS": "Prioritas", "NAMA_OUTLET": "Outlet",
        "USIA": st.column_config.NumberColumn("Usia", format="%.0f th"),
        "SALDO_MENGENDAP": st.column_config.NumberColumn("Saldo", format="Rp%d"),
        "RATA_MUTASI_KREDIT": st.column_config.NumberColumn("Mutasi kredit", format="Rp%d"),
        "FREKUENSI_TRANSAKSI": st.column_config.NumberColumn("Transaksi/bln"),
        "PUNYA_NO_HP": st.column_config.CheckboxColumn("No. HP"), "KELOMPOK_MITRA": "Mitra", "PRODUCT_CODE": "Produk"})
    st.caption("ID nasabah adalah kode samaran. Pencocokan ke CIF asli dilakukan petugas berwenang dengan file kunci yang tidak dimuat di dashboard.")
    footer()

def simulasi_penempatan():
    kepala("Simulasi penempatan", "Ubah nilai profil untuk melihat segmen yang dikenali Random Forest beserta kategori prioritasnya. "
           "Hasil diperbarui setiap kali nilai diubah.")
    mdl, dilatih_ulang = muat_model(A); pk = meta["pilihan_kat"]
    if dilatih_ulang:
        st.caption("Model disiapkan ulang di server dari data segmen dengan parameter terbaik hasil penelitian, "
                   "karena versi scikit-learn server berbeda dengan versi saat pelatihan.")
    tab1, tab2 = st.tabs([":material/person: Satu profil", ":material/upload_file: Banyak profil (unggah file)"])
    with tab1:
        a, b = st.columns([1, 1.15], gap="large")
        with a, st.container(border=True, key="card_form"):
            st.markdown("#### Profil nasabah")
            usia = st.slider("Usia (tahun)", 18, 100, 62)
            saldo = st.select_slider("Saldo mengendap", options=[5e4, 1e5, 2e5, 3e5, 5e5, 1e6, 2e6, 5e6, 1e7, 2e7, 5e7], value=3e5, format_func=rp)
            mut = st.slider("Rata-rata mutasi kredit (juta Rp)", 1.5, 6.5, 2.8, 0.1, format="%.1f")
            x1, x2 = st.columns(2)
            lama = x1.slider("Lama menjadi nasabah (th)", 1, 40, 10)
            frek = x2.slider("Transaksi per bulan", 1, 15, 5)
            x1, x2 = st.columns(2)
            rek = x1.number_input("Jumlah rekening", 1, 10, 1)
            hpv = x2.segmented_control("Nomor HP tercatat", ["Ya", "Tidak"], default="Ya")
            with st.expander("Atribut kategorikal"):
                isi = {k: st.selectbox(LABEL_VAR.get(k, k), v, index=v.index(df[k].mode()[0]) if df[k].mode()[0] in v else 0) for k, v in pk.items()}
        x = pd.DataFrame([{"USIA": usia, "SALDO_MENGENDAP": saldo, "RATA_MUTASI_KREDIT": mut * 1e6, "LAMA_NASABAH": lama,
                           "FREKUENSI_TRANSAKSI": frek, "RASIO_SALDO_MUTASI": saldo / (mut * 1e6), "JUMLAH_REKENING": rek,
                           "PUNYA_NO_HP": int((hpv or "Ya") == "Ya"), **isi}])[meta["fitur_num"] + meta["fitur_kat"]]
        s = int(mdl.predict(x)[0]); pr = mdl.predict_proba(x)[0]; p_ = prio.loc[s, "Prioritas"]
        with b:
            st.markdown(f"""<div class="result" style="--c:{WARNA_ID[s]};--t:#fff;--v:{pr.max() * 100:.0f}"><div class="top"><div>
                <div class="lb">Profil ini paling mirip dengan</div><div class="big">{esc(nm(s))}</div>{stamp(p_)}</div>
                <div class="conf"><div><b>{des(pr.max() * 100, 0)}%</b><small>keyakinan</small></div></div></div>
                <p>{esc(prio.loc[s, 'Arah pendekatan layanan'])}</p></div>""", unsafe_allow_html=True)
            st.write("")
            # posisi masukan dibanding rata-rata tiap segmen pada skala 0-1 antarsegmen
            vv = ["USIA", "SALDO_MENGENDAP", "RATA_MUTASI_KREDIT", "LAMA_NASABAH", "FREKUENSI_TRANSAKSI"]
            tr = lambda v, a_: np.log(a_) if v == "SALDO_MENGENDAP" else a_
            nilai = {"USIA": usia, "SALDO_MENGENDAP": saldo, "RATA_MUTASI_KREDIT": mut * 1e6, "LAMA_NASABAH": lama, "FREKUENSI_TRANSAKSI": frek}
            f = go.Figure()
            for i_, v in enumerate(vv):
                col = tr(v, profil[v]); lo, hi = col.min(), col.max(); sp = (hi - lo) or 1
                f.add_shape(type="line", x0=0, x1=1, y0=i_, y1=i_, line=dict(color="#E3E9F2", width=8), layer="below")
                for t in SEGS:
                    f.add_trace(go.Scatter(x=[(col[t] - lo) / sp], y=[i_], mode="markers", showlegend=i_ == 0, name=nm(t), legendgroup=str(t),
                                           marker=dict(size=13 if t == s else 10, color=WARNA_ID[t], opacity=1 if t == s else .5,
                                                       line=dict(color="#fff", width=1.5)),
                                           hovertemplate=f"{nm(t)}: rata-rata {LABEL_VAR[v].lower()}<extra></extra>"))
                xv = float(np.clip((tr(v, nilai[v]) - lo) / sp, -0.12, 1.12))
                f.add_trace(go.Scatter(x=[xv], y=[i_], mode="markers", name="Profil masukan", showlegend=i_ == 0, legendgroup="in",
                                       marker=dict(symbol="diamond", size=17, color=INK, line=dict(color=GOLD, width=2.5)),
                                       hovertemplate=f"Profil masukan: {LABEL_VAR[v].lower()}<extra></extra>"))
            f.update_yaxes(tickvals=list(range(len(vv))), ticktext=[LABEL_VAR[v] for v in vv], autorange="reversed", showgrid=False, zeroline=False)
            f.update_xaxes(range=[-0.18, 1.18], tickvals=[0, 1], ticktext=["terendah antarsegmen", "tertinggi"], showgrid=False, zeroline=False)
            card_chart(f.update_layout(title="Posisi profil masukan terhadap rata-rata tiap segmen", height=380, margin=dict(b=70),
                                       legend=dict(orientation="h", y=-0.2, yanchor="top")), key="posisi")
            f = go.Figure(go.Bar(x=pr, y=[nm(k) for k in mdl.classes_], orientation="h", marker_color=[WARNA_ID[int(k)] for k in mdl.classes_],
                                 marker_opacity=[1 if int(k) == s else .45 for k in mdl.classes_],
                                 text=[f"{v * 100:.0f}%" for v in pr], textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
            card_chart(f.update_layout(title="Probabilitas keanggotaan segmen", height=max(220, 110 + 34 * len(SEGS)), bargap=.35,
                                       xaxis=dict(range=[0, 1.12], tickformat=".0%"), yaxis=dict(autorange="reversed")), key="proba")
            st.caption("Simulasi ini menunjukkan cara segmen dikenali dari profil nasabah. Penempatan nasabah dan tindak lanjutnya tetap menjadi keputusan bank.")
    with tab2:
        st.markdown("Unggah file CSV atau XLSX dengan kolom: `" + "`, `".join(meta["fitur_num"] + meta["fitur_kat"]) +
                    "`. Kolom `RASIO_SALDO_MUTASI` boleh dikosongkan karena dihitung otomatis.")
        up = st.file_uploader("File profil nasabah", type=["csv", "xlsx"])
        if up:
            bb = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_excel(up)
            if "RASIO_SALDO_MUTASI" not in bb or bb["RASIO_SALDO_MUTASI"].isna().any():
                bb["RASIO_SALDO_MUTASI"] = bb["SALDO_MENGENDAP"] / bb["RATA_MUTASI_KREDIT"]
            kurang = [k for k in meta["fitur_num"] + meta["fitur_kat"] if k not in bb]
            if kurang: st.error(f"Kolom berikut belum ada di file: {', '.join(kurang)}. Tambahkan kolom tersebut lalu unggah ulang.")
            else:
                bb["SEGMEN"] = mdl.predict(bb[meta["fitur_num"] + meta["fitur_kat"]])
                bb["NAMA_SEGMEN"] = bb["SEGMEN"].map(nm); bb["PRIORITAS"] = bb["SEGMEN"].map(prio["Prioritas"])
                rk = bb["NAMA_SEGMEN"].value_counts().reindex(URUT_SEG).dropna()
                st.markdown(" ".join(f'<span class="chip" style="--s:{WARNA_SEG[k]}">{esc(k)} <span>{ribu(v)}</span></span>' for k, v in rk.items()),
                            unsafe_allow_html=True)
                st.dataframe(bb, width="stretch")
                st.download_button("Unduh hasil (CSV)", bb.to_csv(index=False).encode(), "hasil_simulasi.csv", "text/csv", icon=":material/download:")
    footer()

HAL = {"ringkasan": st.Page(ringkasan, title="Ringkasan", icon=":material/space_dashboard:", default=True),
       "profil": st.Page(profil_segmen, title="Profil segmen", icon=":material/groups:", url_path="profil"),
       "variabel": st.Page(variabel_penentu, title="Variabel penentu", icon=":material/account_tree:", url_path="variabel"),
       "prioritas": st.Page(prioritas, title="Prioritas layanan", icon=":material/flag:", url_path="prioritas"),
       "simulasi": st.Page(simulasi_penempatan, title="Simulasi penempatan", icon=":material/science:", url_path="simulasi")}
pg = st.navigation(list(HAL.values()), position="top")
pg.run()
