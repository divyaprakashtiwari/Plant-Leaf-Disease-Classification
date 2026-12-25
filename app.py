from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src.info import CLASS_INFO
from src.predict import predict, is_loaded, INFO, CONF_THRESHOLD, CLASS_NAMES, pretty

ROOT = Path(__file__).parent
RES = ROOT / "results"
SAMPLES = sorted((ROOT / "sample_images").glob("*.*"))
RAW_BY_PRETTY = {pretty(c): c for c in CLASS_NAMES}

MOSS, RUST, OCHRE = "#2E5E3E", "#8B4A2B", "#B8861B"

st.set_page_config(page_title="Leaf check", page_icon=":material/eco:", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600&family=Young+Serif&display=swap');

[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"], [data-testid="stAppDeployButton"], [data-testid="stMainMenu"],
#MainMenu, footer { display: none; }
.block-container { padding-top: 2.4rem; max-width: 1080px; }

h1, h2, h3 { font-family: 'Young Serif', Georgia, serif !important; font-weight: 400 !important;
             letter-spacing: -0.01em; }
h1 { font-size: 2.7rem !important; margin-bottom: .1rem; }
h2 { font-size: 1.6rem !important; margin-top: 2rem; }
.stApp p, .stApp li, .stApp label, .stApp td, .stApp th, .stApp input, .stApp button {
    font-family: 'Instrument Sans', 'Segoe UI', system-ui, sans-serif; }

.lede { font-size: 1.12rem; line-height: 1.6; max-width: 40rem; color: #3B4A40; margin: 0 0 1.6rem; }
.empty { color: #5B6A5F; margin-top: 1.2rem; }

[data-testid="stFileUploaderDropzone"] { border: 1.5px dashed #7C8C7F; background: #F7F9F4; }
[data-testid="stImage"] img { border: 12px solid #F7F9F4; outline: 1px solid #1C2A21;
                              border-radius: 0; transform: rotate(-0.5deg); }
[data-testid="stImageCaption"] { color: #4C5B50; padding-left: 12px; }

.slip { background: #F7F9F4; border-left: 7px solid var(--c); padding: 1.1rem 1.4rem 1.3rem;
        border-radius: 2px 12px 12px 2px; }
.slip .kicker { margin: 0; color: #4C5B50; }
.slip .cond { font-family: 'Young Serif', Georgia, serif; font-size: 2.2rem; line-height: 1.12;
              color: var(--c); margin: .15rem 0 .5rem; }
.slip .sure { margin: 0 0 .9rem; font-weight: 600; }
.slip .note { margin: 0 0 .6rem; line-height: 1.55; color: #33423A; }
.slip .small { margin: 0; font-size: .9rem; color: #5B6A5F; line-height: 1.5; }

.bars { margin-top: 1.5rem; }
.bar-row { margin-bottom: .8rem; }
.bar-top { display: flex; justify-content: space-between; font-size: .95rem; margin-bottom: 3px; }
.track { height: 6px; background: #D3DBD0; border-radius: 3px; overflow: hidden; }
.fill { height: 100%; background: #8FA394; }
.bar-row:first-child .fill { background: var(--c); }

.loader { margin: 1.4rem 0 .4rem; max-width: 22rem; }
.loader p { margin: 0 0 .45rem; color: #4C5B50; }
.loader-bar { height: 4px; background: #D3DBD0; border-radius: 2px; overflow: hidden; }
.loader-bar::after { content: ""; display: block; height: 100%; width: 35%; background: #2E5E3E;
                     animation: sweep 1.1s ease-in-out infinite; }
@keyframes sweep { 0% { transform: translateX(-100%); } 100% { transform: translateX(300%); } }
@media (prefers-reduced-motion: reduce) { .loader-bar::after { animation: none; width: 100%; } }

.brand { font-family: 'Young Serif', Georgia, serif; font-size: 1.8rem; margin: .2rem 0 1.2rem; }
.side-note { font-size: .88rem; line-height: 1.5; opacity: .85; margin-top: 2rem; }
</style>
""", unsafe_allow_html=True)


# ---------- helpers ----------
def info_for(raw):
    return CLASS_INFO.get(raw, (pretty(raw), "", ""))


def friendly(raw):
    crop, cond, _ = info_for(raw)
    return f"{crop} {cond[:1].lower() + cond[1:]}".strip()


@st.cache_data
def load_report():
    rep = pd.read_csv(RES / "test_classification_report.csv", index_col=0)
    rep.index = [i.replace("Tomato Tomato", "Tomato") for i in rep.index]
    return rep


def class_rows(rep):
    return rep[~rep.index.isin(["accuracy", "macro avg", "weighted avg"])]


def bars_html(top, color):
    rows = []
    for name, p in top:
        raw = RAW_BY_PRETTY.get(name)
        label = friendly(raw) if raw else name
        rows.append(
            f'<div class="bar-row"><div class="bar-top"><span>{label}</span><span>{p:.1%}</span></div>'
            f'<div class="track"><div class="fill" style="width:{p * 100:.1f}%"></div></div></div>')
    return f'<div class="bars" style="--c:{color}">' + "".join(rows) + "</div>"


# ---------- pages ----------
def check_page():
    st.markdown("# Leaf check")
    st.markdown('<p class="lede">Add a photo of a single pepper, potato or tomato leaf. '
                'The model names the crop and says which of 15 conditions it sees, '
                'including healthy.</p>', unsafe_allow_html=True)

    up = st.file_uploader("Photo of a leaf (jpg or png)", type=["jpg", "jpeg", "png"])
    samples = {friendly(p.stem): p for p in SAMPLES}
    pick = None
    if samples:
        pick = st.selectbox("No photo handy? Try one from the test set.", list(samples),
                            index=None, placeholder="Choose a sample")

    image, caption = None, None
    if up is not None:
        image, caption = ImageOps.exif_transpose(Image.open(up)), "Your photo"
    elif pick:
        image, caption = Image.open(samples[pick]), f"Test-set sample. Its true label: {pick}"

    if image is None:
        st.markdown('<p class="empty">Nothing to check yet. Add a photo or pick a sample above.</p>',
                    unsafe_allow_html=True)
        return

    holder = st.empty()
    msg = ("Looking at the leaf..." if is_loaded()
           else "Waking up the model. The first check takes a little longer.")
    holder.markdown(f'<div class="loader"><p>{msg}</p><div class="loader-bar"></div></div>',
                    unsafe_allow_html=True)
    top, confident = predict(image)
    holder.empty()
    name, conf = top[0]
    raw = RAW_BY_PRETTY.get(name)
    crop, cond, note = info_for(raw)
    healthy = cond == "Healthy"

    if not confident:
        color, kicker, headline = OCHRE, "Not sure. Best guess is", f"{crop} {cond[:1].lower() + cond[1:]}"
        sure = f"{conf:.1%} sure, below the {CONF_THRESHOLD:.0%} needed to call it."
    elif healthy:
        color, kicker, headline, sure = MOSS, crop, "Looks healthy", f"{conf:.1%} sure"
    else:
        color, kicker, headline, sure = RUST, crop, cond, f"{conf:.1%} sure"

    extra = []
    if not confident:
        extra.append("Try a sharper photo of one leaf against a plain background.")
    elif not healthy:
        extra.append("Check with a local agriculture office before treating anything.")
    try:
        precision = class_rows(load_report()).loc[name, "precision"]
        extra.append(f"On the test photos, when the model said {friendly(raw)}, it was right "
                     f"{precision:.0%} of the time.")
    except KeyError:
        pass
    small = " ".join(extra)

    left, right = st.columns([5, 4], gap="large")
    with left:
        st.image(image, caption=caption, width="stretch")
    with right:
        st.markdown(
            f'<div class="slip" style="--c:{color}">'
            f'<p class="kicker">{kicker}</p><p class="cond">{headline}</p>'
            f'<p class="sure">{sure}</p><p class="note">{note}</p><p class="small">{small}</p></div>',
            unsafe_allow_html=True)
        st.markdown(bars_html(top, color), unsafe_allow_html=True)


def performance_page():
    st.markdown("# How well it works")
    cmp_df = pd.read_csv(RES / "model_comparison.csv", index_col=0)
    base, tr = cmp_df.loc["Baseline CNN"], cmp_df.loc["EfficientNetB0 transfer"]
    st.markdown(
        f'<p class="lede">Two networks were trained on the same photos. A small one built from scratch '
        f'got {base["val_accuracy"]:.0%} of the validation photos right. One that started from '
        f'ImageNet knowledge and was then fine-tuned got {tr["val_accuracy"]:.0%}.</p>',
        unsafe_allow_html=True)
    st.dataframe(cmp_df, width="stretch")

    st.markdown("## Learning curves")
    a, b = st.columns(2)
    a.image(str(RES / "baseline_curves.png"), caption="Baseline CNN, unsteady on validation photos")
    b.image(str(RES / "transfer_curves.png"), caption="EfficientNetB0, fine-tuning starts after epoch 8")

    rep = load_report()
    rows = class_rows(rep)
    st.markdown("## Final test")
    st.markdown(
        f'<p class="lede">On {int(rows["support"].sum()):,} photos kept aside until the very end, '
        f'the chosen model got {INFO["test_accuracy"]:.1%} right, with a macro F1 of '
        f'{INFO["test_macro_f1"]:.3f}. Per class:</p>', unsafe_allow_html=True)
    st.dataframe(rows[["precision", "recall", "f1-score", "support"]].round(3), width="stretch")


def mistakes_page():
    st.markdown("# Where it goes wrong")
    st.markdown(
        '<p class="lede">Most mistakes happen between tomato diseases that leave similar brown spots. '
        'Target spot soaks up the most errors: spider mites were called target spot 18 times, '
        'early blight 14, septoria leaf spot 11, bacterial spot 10 and leaf mold 8. '
        'Some wrong answers still come with high confidence, so a confident answer is not a guarantee.</p>',
        unsafe_allow_html=True)
    st.image(str(RES / "confusion_matrix.png"), caption="Confusion matrix on the test photos")
    st.markdown("## Photos it got wrong")
    st.image(str(RES / "misclassified_examples.png"), caption="Misclassified test photos")
    st.markdown("## The low-confidence warning")
    # Numbers measured on the test set with a 0.7 threshold (see notebook, cell 22).
    st.markdown(
        f'<p class="lede">With the warning set at {CONF_THRESHOLD:.0%}, the model answered 92.4% of test '
        'photos. Those answers were right 97.5% of the time. The 7.6% it flagged were right only '
        '58.9% of the time. The threshold was picked on validation photos of the 15 known classes, '
        'so it is not proof that the model can spot a plant it was never shown.</p>',
        unsafe_allow_html=True)
    st.image(str(RES / "sample_predictions.png"), caption="Random test predictions")


def about_page():
    st.markdown("# About this project")
    st.markdown(
        '<p class="lede">A classroom project that sorts leaf photos into 15 conditions. '
        'It is a learning tool, not advice for treating crops.</p>', unsafe_allow_html=True)
    st.markdown("## Data")
    st.write("PlantVillage from Kaggle (emmarex/plantdisease): 20,638 photos of pepper, potato and "
             "tomato leaves in 15 classes. Photos were taken on plain backgrounds, so real field "
             "photos may do worse. The same leaf can appear in several photos, so train and test "
             "images may look alike.")
    st.markdown("## Model")
    st.write("EfficientNetB0 with pretrained ImageNet weights, trained first on a new final layer "
             "and then fine-tuned. A small CNN trained from scratch was the baseline.")
    st.markdown("## What it can recognise")
    for c in CLASS_NAMES:
        st.write(f"- {friendly(c)}")


# ---------- sidebar and routing ----------
PAGES = {
    "Check a leaf": check_page,
    "How well it works": performance_page,
    "Where it goes wrong": mistakes_page,
    "About": about_page,
}

with st.sidebar:
    st.markdown('<p class="brand">Leaf check</p>', unsafe_allow_html=True)
    page = st.radio("Pages", list(PAGES), label_visibility="collapsed")
    try:
        n = int(class_rows(load_report())["support"].sum())
        st.markdown(f'<p class="side-note">Tested on {n:,} photos it never trained on: '
                    f'{INFO["test_accuracy"]:.1%} correct. Classroom project, not farming advice.</p>',
                    unsafe_allow_html=True)
    except Exception:
        pass

PAGES[page]()