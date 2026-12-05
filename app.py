"""Smart Agricultural Advisor: Streamlit app (mobile-first, 375 px layout).

Crop recommendation: Random Forest.  Yield estimate: XGBoost.  Train with `python train.py`.
"""
import html
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="Smart Agricultural Advisor", page_icon="🌾", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&display=swap');
html, body, [class*="css"], .stApp, button, input, textarea { font-family: 'Cairo', sans-serif !important; }
.stApp { background: #f6fbf7; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { max-width: 1240px; padding: 1.2rem 1.2rem 3rem; }
/* nested columns (inside the form) always stay side by side */
div[data-testid="stColumn"] div[data-testid="stHorizontalBlock"] { flex-direction:row !important; flex-wrap:nowrap !important; }
/* outer layout: result first on phones, form left and result right on wide screens */
div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] .st-key-formcol) { flex-wrap:wrap !important; flex-direction:row !important; gap:24px !important; }
div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] .st-key-formcol) > div[data-testid="stColumn"] { flex:1 1 100% !important; width:100% !important; min-width:0 !important; }
.placeholder { display:none; }
@media (min-width: 900px) {
  div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] .st-key-formcol) { flex-wrap:nowrap !important; flex-direction:row-reverse !important; }
  div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] .st-key-formcol) > div[data-testid="stColumn"] { flex:1 1 0 !important; width:auto !important; }
  .placeholder { display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center;
    min-height:420px; border:2px dashed #cfe5d5; border-radius:22px; color:#6b7f72; padding:24px; margin-top:6px; }
  .placeholder .big { font-size:22px; }
}
.brand { display:flex; align-items:center; gap:12px; margin-bottom:14px; }
.brand .logo { width:52px; height:52px; border-radius:14px; background:#e3f1e7; display:flex;
  align-items:center; justify-content:center; font-size:30px; }
.brand .ar { font-size:22px; font-weight:800; color:#14301f; line-height:1.2; }
.brand .en { font-size:14px; color:#6b7f72; line-height:1.2; }
.hero { background:linear-gradient(135deg,#0f4223 0%,#2d7a4d 100%); color:#fff; border-radius:22px;
  padding:20px 22px; margin-bottom:16px; }
.hero h1 { color:#fff; font-size:27px; font-weight:800; line-height:1.15; margin:0 0 10px; padding:0; }
.hero p { margin:0; font-size:14px; opacity:.95; }
.sec { display:flex; align-items:center; gap:10px; font-weight:700; font-size:18px; color:#14301f; margin:12px 0 8px; }
.sec .ic { width:38px; height:38px; border-radius:11px; background:#e3f1e7; display:flex; align-items:center;
  justify-content:center; font-size:20px; }
/* inputs as cards */
div[data-testid="stNumberInput"] > div, div[data-testid="stSelectbox"] > div { background:transparent; }
div[data-testid="stNumberInput"] label p, div[data-testid="stSelectbox"] label p,
div[data-testid="stSegmentedControl"] label p { font-size:14px; color:#14301f; font-weight:600; }
div[data-testid="stNumberInput"] [data-baseweb="input"], div[data-testid="stSelectbox"] [data-baseweb="select"] > div {
  background:#ebf5ee; border:none; border-radius:16px; }
div[data-testid="stNumberInput"] input { font-size:24px; font-weight:800; color:#1f7a45; background:transparent; }
div[data-testid="stNumberInput"] button { background:transparent; color:#6b7f72; }
div[data-testid="stSelectbox"] div[data-baseweb="select"] * { font-weight:700; color:#1f7a45; }
/* chips */
div[data-testid="stSegmentedControl"] button { border-radius:14px !important; min-height:44px; font-weight:600;
  background:#fff; border:1px solid #dcebe0; color:#14301f; }
div[data-testid="stSegmentedControl"] button[aria-checked="true"], div[data-testid="stSegmentedControl"] button[kind="segmented_controlActive"] {
  background:#1f7a45 !important; color:#fff !important; font-weight:800; }
div[data-testid="stSegmentedControl"] button { flex:1; }
button[data-testid="stBaseButton-segmented_controlActive"] { background:#1f7a45 !important; color:#fff !important; border-color:#1f7a45 !important; }
button[data-testid="stBaseButton-segmented_controlActive"] * { color:#fff !important; font-weight:800; }
div[data-testid="stColumn"] div[data-testid="stHorizontalBlock"] { gap:12px !important; }
div[data-testid="stColumn"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] { min-width:0 !important; flex:1 1 0 !important; width:auto !important; }
div[data-testid="stCaptionContainer"] { margin-top:-6px; }
div[data-testid="stNumberInput"] input { min-width:0; width:100%; }
div[data-testid="stButtonGroup"] button[aria-checked="true"], div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"],
div[data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_controlActive"] { background:#1f7a45 !important; color:#fff !important; border-color:#1f7a45 !important; }
div[data-testid="stButtonGroup"] button[aria-checked="true"] *, div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] * { color:#fff !important; font-weight:800; }
div[data-testid="stButtonGroup"] button { flex:1; border-radius:14px !important; min-height:44px; background:#fff; border:1px solid #dcebe0; }
/* primary button */
div.stButton > button { width:100%; background:#1f7a45; color:#fff; border:none; border-radius:999px;
  height:56px; font-size:19px; font-weight:800; }
div.stButton > button:hover { background:#17653a; color:#fff; }
div.stButton > button:disabled { background:#a9c9b5; color:#fff; }
.err { color:#d23f3f; font-size:13px; margin:-8px 0 8px 6px; }
/* result */
.card { background:#fff; border:1px solid #dcebe0; border-radius:22px; padding:16px; margin-bottom:14px; }
.card h4 { margin:0 0 2px; font-size:18px; color:#14301f; }
.card .sub { color:#6b7f72; font-size:13px; margin-bottom:10px; }
.grid { display:grid; grid-template-columns:repeat(3,1fr); gap:8px; }
.cell { background:#ebf5ee; border-radius:14px; padding:8px 10px; }
.cell .k { font-size:12px; color:#6b7f72; } .cell .v { font-size:16px; font-weight:800; color:#1f7a45; }
.eyebrow { text-align:center; letter-spacing:.15em; font-size:12px; font-weight:700; color:#6b7f72; text-transform:uppercase; }
.big { text-align:center; font-size:32px; font-weight:800; color:#1f7a45; line-height:1.2; }
.conf { text-align:center; font-size:13px; color:#6b7f72; margin-bottom:10px; }
.row { display:flex; align-items:center; gap:10px; margin:6px 0; font-size:15px; color:#14301f; }
.row .n { width:92px; } .row .p { width:44px; text-align:right; color:#6b7f72; }
.bar { flex:1; height:10px; border-radius:6px; background:#e6efe9; overflow:hidden; }
.bar > span { display:block; height:100%; background:#4caf50; border-radius:6px; }
.gauge { position:relative; height:12px; border-radius:6px; background:linear-gradient(90deg,#f0c43f,#7cb342,#2d7a4d); margin:12px 0 4px; }
.gauge i { position:absolute; top:-5px; width:6px; height:22px; border-radius:3px; background:#0f4223; transform:translateX(-3px); }
.scale { display:flex; justify-content:space-between; font-size:12px; color:#6b7f72; }
.why { background:#fdf5e1; border-radius:18px; padding:14px 16px; color:#7a6420; margin-bottom:14px; font-size:14px; }
.why b { display:block; font-size:16px; margin-bottom:4px; }
.warn { background:#fdeceb; border-radius:14px; padding:10px 14px; color:#b03030; font-size:13px; margin-bottom:14px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

def icon(size):
    return ('<svg width="%d" height="%d" viewBox="0 0 24 24" fill="none" stroke="#1f7a45" stroke-width="2" '
            'stroke-linecap="round" stroke-linejoin="round"><path d="M12 21V10"/><path d="M12 14C12 9 8 6 4 6c0 5 3 8 8 8z"/>'
            '<path d="M12 11c0-4 3-7 8-7 0 5-3 8-8 8z"/></svg>' % (size, size))


def md(text):
    st.markdown(text.replace("{LOGO}", icon(30)).replace("{LEAF}", icon(22)).replace("{SUN}", SUN), unsafe_allow_html=True)


SUN = ('<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#1f7a45" stroke-width="2" stroke-linecap="round">'
       '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>')



@st.cache_resource
def load():
    crop = joblib.load(BASE / "models" / "crop_model.joblib")
    yld = joblib.load(BASE / "models" / "yield_model.joblib")
    opts = json.loads((BASE / "models" / "options.json").read_text())
    return crop, yld, opts


crop_art, yield_art, OPTS = load()
R = OPTS["ranges"]
SOIL_LABELS = {s: (s[:-5] if s.endswith(" soil") else s).capitalize() for s in OPTS["soil"]}
if len(set(SOIL_LABELS.values())) != len(SOIL_LABELS):
    SOIL_LABELS = {s: s.capitalize() for s in OPTS["soil"]}


def fmt(x):
    return f"{x:g}"


def predict(v):
    """v: dict of the form values. Returns crop, top3, yield info."""
    row = pd.DataFrame([{
        "SEASON": v["season"], "WATER_SOURCE": v["water"], "SOIL_PH": v["ph"], "TEMP": v["temp"],
        "RELATIVE_HUMIDITY": v["hum"], "N": v["n"], "P": v["p"], "K": v["k"], "soil_clean": v["soil"],
    }])
    for col, le in crop_art["encoders"].items():
        row[col] = le.transform(row[col])
    x = crop_art["scaler"].transform(row[crop_art["columns"]])
    rf = crop_art["model"]
    proba = rf.predict_proba(x)[0]
    order = proba.argsort()[::-1][:3]
    top3 = [(str(rf.classes_[i]), float(proba[i]) * 100) for i in order]

    yrow = pd.DataFrame([{"Fertilizer": v["fert"], "temp": v["temp"], "N": v["n"], "P": v["p"], "K": v["k"]}])
    y = float(yield_art["model"].predict(yield_art["scaler"].transform(yrow[yield_art["columns"]]))[0])
    outside = [c for c, val in [("Fertilizer", v["fert"]), ("Temperature", v["temp"]), ("N", v["n"]),
                                ("P", v["p"]), ("K", v["k"])]
               if not OPTS["yield_input_ranges"][{"Temperature": "temp"}.get(c, c)][0] <= val
               <= OPTS["yield_input_ranges"][{"Temperature": "temp"}.get(c, c)][1]]
    return top3, y, outside


def why_text(crop, v):
    prof = OPTS["crop_profile"].get(crop)
    if not prof:
        return ""
    ok = []
    for key, label, unit in [("ph", "pH", ""), ("hum", "humidity", "%"), ("temp", "temperature", "°C"),
                             ("n", "N", ""), ("p", "P", ""), ("k", "K", "")]:
        col = {"ph": "SOIL_PH", "hum": "RELATIVE_HUMIDITY", "temp": "TEMP", "n": "N", "p": "P", "k": "K"}[key]
        lo, hi = prof[col]
        if lo <= v[key] <= hi:
            ok.append(f"{label} {fmt(v[key])}{unit}")
    if v["season"] == prof["season"]:
        ok.append(v["season"].capitalize())
    if v["water"] == prof["water_source"]:
        ok.append(v["water"])
    if not ok:
        return f"None of your inputs fall in {crop}'s typical range. It is the closest match the model found."
    return f"{', '.join(ok)} fall in the typical range for {crop} in the training data."


def inputs_form():
    md("""<div class="brand"><div class="logo">{LOGO}</div><div>
      <div class="ar">المرشد الزراعي الذكي</div><div class="en">Smart Agricultural Advisor</div></div></div>
      <div class="hero"><h1>Choose the right crop<br>with confidence</h1>
      <p>Enter your soil, weather and water data.</p></div>
      <div class="sec"><div class="ic">{LEAF}</div>Soil data</div>""")
    vals, bad = {}, False

    def num(col, key, label, rng, step, container):
        nonlocal bad
        with container:
            v = st.number_input(f"{label}", value=None, placeholder="—", step=step, key=key,
                                format="%.1f" if step < 1 else "%d")
            st.caption(f"{fmt(rng[0])} – {fmt(rng[1])}")
            if v is not None and not rng[0] <= v <= rng[1]:
                st.markdown(f'<div class="err">Must be {fmt(rng[0])} – {fmt(rng[1])}</div>', unsafe_allow_html=True)
                bad = True
            vals[key] = v

    a, b = st.columns(2)
    num("N", "n", "N: Nitrogen", R["N"], 1, a)
    num("P", "p", "P: Phosphorus", R["P"], 1, b)
    a, b = st.columns(2)
    num("K", "k", "K: Potassium", R["K"], 1, a)
    num("SOIL_PH", "ph", "pH: Soil pH", R["SOIL_PH"], 0.1, b)
    md('<div class="sec"><div class="ic">{SUN}</div>Weather, water &amp; soil</div>')
    a, b = st.columns(2)
    num("TEMP", "temp", "Temperature °C", R["TEMP"], 0.5, a)
    num("RELATIVE_HUMIDITY", "hum", "Humidity %", R["RELATIVE_HUMIDITY"], 1, b)
    vals["season"] = st.segmented_control("Season", OPTS["season"], format_func=str.capitalize,
                                          key="season", width="stretch")
    vals["water"] = st.segmented_control("Water source", OPTS["water_source"], format_func=str.capitalize,
                                         key="water", width="stretch")
    a, b = st.columns(2)
    with a:
        vals["soil"] = st.selectbox("Soil type", OPTS["soil"], index=None, placeholder="—",
                                    format_func=SOIL_LABELS.get, key="soil")
        st.caption(f"{len(OPTS['soil'])} soil types")
    with b:
        f = st.number_input("Fertilizer", value=None, placeholder=f"{OPTS['fertilizer_default']}", step=1.0,
                            key="fert", format="%.1f")
        st.caption("Optional")
        vals["fert"] = OPTS["fertilizer_default"] if f is None else f

    required = ["n", "p", "k", "ph", "temp", "hum", "season", "water", "soil"]
    missing = [k for k in required if vals[k] in (None, "")]
    if st.button("Get Recommendation", disabled=bool(missing) or bad, width="stretch"):
        st.session_state["result"] = vals
        st.session_state["scroll_top"] = True
        st.rerun()
    if missing and not bad:
        st.caption("Fill every field except Fertilizer to continue.")


def result_view(v):
    top3, y, outside = predict(v)
    best, conf = top3[0]
    md("""<div class="hero"><h1>Your recommendation<br>is ready</h1>
      <p>Top crop, yield estimate and how confident the model is in each number.</p></div>""")
    cells = [("N", fmt(v["n"])), ("P", fmt(v["p"])), ("K", fmt(v["k"])), ("pH", fmt(v["ph"])),
             ("Temp", f"{fmt(v['temp'])}°C"), ("Humidity", f"{fmt(v['hum'])}%"),
             ("Season", v["season"].capitalize()), ("Water", v["water"].capitalize()),
             ("Soil", SOIL_LABELS[v["soil"]])]
    st.markdown('<div class="card"><h4>Your inputs</h4><div class="sub">What we used to run the models</div><div class="grid">'
                + "".join(f'<div class="cell"><div class="k">{k}</div><div class="v">{html.escape(val)}</div></div>'
                          for k, val in cells) + "</div></div>", unsafe_allow_html=True)
    rows = "".join(f'<div class="row"><div class="n">{html.escape(n)}</div><div class="bar"><span style="width:{max(p, 0.6):.1f}%"></span></div>'
                   f'<div class="p">{p:.1f}%</div></div>' for n, p in top3)
    st.markdown(f'<div class="card"><div class="eyebrow">Recommended crop</div><div class="big">{html.escape(best)}</div>'
                f'<div class="conf">{conf:.0f}% confidence match</div>{rows}</div>', unsafe_allow_html=True)
    lo, hi = OPTS["yield_range"]
    pos = min(max((y - lo) / (hi - lo), 0), 1) * 100
    p33, p67 = OPTS["yield_percentiles"]["33"], OPTS["yield_percentiles"]["67"]
    level = "Low" if y < p33 else ("Average" if y < p67 else "High")
    st.markdown(f'<div class="card"><div class="eyebrow">Estimated yield</div><div class="big">{y:.2f} t/ha</div>'
                f'<div class="conf">{level} compared with the training data</div>'
                f'<div class="gauge"><i style="left:{pos:.1f}%"></i></div>'
                f'<div class="scale"><span>{lo:.1f}</span><span>{hi:.1f}</span></div></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="why"><b>Why this crop?</b>{html.escape(why_text(best, v))}</div>', unsafe_allow_html=True)
    if outside:
        st.markdown('<div class="warn">The yield model was trained on a narrow range of '
                    f'{html.escape(", ".join(outside))}. Your values are outside it, so treat the yield as a rough guide.</div>',
                    unsafe_allow_html=True)
    m = OPTS["metrics"]
    st.markdown(f'<div class="card"><h4>How reliable is it?</h4><div class="sub">Crop model accuracy {m["crop_accuracy"]}% on held-out data. '
                f'Yield model R² {m["yield_r2"]}%, average error {m["yield_mae"]} t/ha. Yield is not the yield of the recommended crop: '
                f'it is estimated from fertilizer, temperature, N, P and K only.</div></div>', unsafe_allow_html=True)
    if st.button("New recommendation", width="stretch"):
        del st.session_state["result"]
        st.rerun()


res_col, form_col = st.columns(2)
with res_col:
    with st.container(key="resultcol"):
        if "result" in st.session_state:
            result_view(st.session_state["result"])
            if st.session_state.pop("scroll_top", False):
                components.html("<script>const m=window.parent.document.querySelector('section.stMain');"
                                "if(m){m.scrollTo({top:0,behavior:'smooth'});}</script>", height=0)
        else:
            st.markdown('<div class="placeholder"><div class="big">Your recommendation will appear here</div>'
                        '<p>Fill in the soil, weather and water data, then press Get Recommendation.</p></div>',
                        unsafe_allow_html=True)
with form_col:
    with st.container(key="formcol"):
        inputs_form()
