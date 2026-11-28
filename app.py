# -*- coding: utf-8 -*-
"""
نظام الإنذار المبكر لتطبيقات البنوك الفلسطينية وتحليل المنافسين
بحث حي ← سحب مراجعات ← هندسة ميزات ← تعلم آلي ← لوحة مقارنة ← تقرير Gemini
"""
import os
import re
import time

import numpy as np
import pandas as pd
import streamlit as st
from google_play_scraper import Sort, app as gp_app, reviews, search
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_score, recall_score, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ───────────────────────── إعداد الصفحة والواجهة العربية ─────────────────────────
st.set_page_config(page_title="الإنذار المبكر لتطبيقات البنوك الفلسطينية",
                   page_icon="🏦", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@400;500;700&display=swap');
html, body, .stApp, [class*="css"] { font-family: 'Tajawal', sans-serif; }
.stApp, section[data-testid="stSidebar"] { direction: rtl; text-align: right; }
[data-testid="stVegaLiteChart"], [data-testid="stDataFrame"] { direction: ltr; }
div[data-testid="stMetric"] { text-align: right; background: rgba(128,128,128,.08);
    padding: 12px 16px; border-radius: 12px; }
textarea, input { direction: rtl; text-align: right; }
</style>
""", unsafe_allow_html=True)

LANG = "ar"  # اللغة ثابتة: عربي فقط

# ───────────────────────── إعدادات ثابتة ─────────────────────────
BANK_PRESETS = {
    "بنك فلسطين": ["بنك فلسطين", "Bank of Palestine"],
    "البنك الإسلامي الفلسطيني": ["البنك الإسلامي الفلسطيني", "Palestine Islamic Bank"],
    "بنك القدس": ["بنك القدس", "Quds Bank"],
    "البنك العربي": ["البنك العربي", "Arab Bank"],
    "بنك القاهرة عمان": ["بنك القاهرة عمان", "Cairo Amman Bank"],
    "البنك الوطني": ["البنك الوطني فلسطين", "National Bank Palestine"],
    "بنك الاستثمار الفلسطيني": ["بنك الاستثمار الفلسطيني", "Palestine Investment Bank"],
    "بنك الإسكان": ["بنك الإسكان للتجارة والتمويل", "Housing Bank Palestine"],
    "بنك الأردن": ["بنك الأردن فلسطين", "Bank of Jordan Palestine"],
    "البنك التجاري الفلسطيني": ["البنك التجاري الفلسطيني", "Palestine Commercial Bank"],
    "صفا بنك": ["صفا بنك", "Safa Bank"],
    "جوال باي (محفظة)": ["جوال باي", "Jawwal Pay"],
}

def normalize(t: str) -> str:
    """توحيد الحروف العربية وإزالة التشكيل والتطويل."""
    t = str(t or "")
    t = re.sub(r"[\u0617-\u061A\u064B-\u0652\u0640]", "", t)
    t = re.sub("[إأآا]", "ا", t)
    return t.replace("ى", "ي").replace("ة", "ه")

# كلمات الأعطال والشكاوى الحرجة (فصحى + لهجة فلسطينية + إنجليزية)
_CRIT_RAW = [
    "لا يعمل", "ما بشتغل", "ما بيشتغل", "مش شغال", "مش راضي يفتح", "لا يفتح", "ما بفتح",
    "يعلق", "معلق", "علق", "هنج", "تهنيج", "يهنج", "توقف", "بطيء", "بطيئ", "بطي",
    "خطأ", "مشكلة", "فشل", "فاشل", "كراش", "تعطل", "عطل", "سيء", "سيئ", "اسوأ",
    "ما وصل", "خصم", "رصيد", "تحويل", "سحب", "احتيال", "نصب",
    "تسجيل الدخول", "الدخول", "رمز التحقق", "بصمة", "سيرفر", "الاتصال", "تحديث",
    "crash", "bug", "error", "otp", "login", "slow", "not working",
]
CRIT_WORDS = sorted({normalize(w).lower() for w in _CRIT_RAW})

REC_CATEGORIES = {
    "تسجيل الدخول والتحقق": (["الدخول", "رمز التحقق", "otp", "login", "بصمه"],
                              "مراجعة خدمة OTP وبوابة تسجيل الدخول وتوفير بدائل للتحقق (بصمة/رمز)."),
    "التحويلات والرصيد": (["تحويل", "رصيد", "خصم", "سحب", "ما وصل"],
                           "تدقيق مسار التحويلات والخصومات وإظهار حالة العملية للعميل فورًا."),
    "الأداء والتعليق": (["يعلق", "معلق", "علق", "هنج", "بطيء", "بطيئ", "slow", "سيرفر"],
                         "تحسين زمن الاستجابة وفحص حِمل الخوادم وتحسين أداء التطبيق على الأجهزة الضعيفة."),
    "الأعطال والتوقف": (["لا يعمل", "ما بشتغل", "ما بيشتغل", "مش شغال", "كراش", "crash", "توقف",
                          "تعطل", "عطل", "error", "bug", "خطا", "فشل", "فاشل", "تحديث"],
                         "فتح تذكرة عاجلة لفريق التطوير وفحص إصدار التحديث الأخير واستقرار التطبيق."),
}
REC_CATEGORIES = {k: ([normalize(w).lower() for w in ws], r) for k, (ws, r) in REC_CATEGORIES.items()}

FEATURES = ["len_chars", "len_words", "n_exclaim", "n_question", "thumbs", "n_crit_words", "hour"]
FEATURE_AR = {
    "len_chars": "طول التعليق (حروف)", "len_words": "عدد الكلمات", "n_exclaim": "علامات التعجب",
    "n_question": "علامات الاستفهام", "thumbs": "عدد الإعجابات",
    "n_crit_words": "كلمات الأعطال الحرجة", "hour": "ساعة النشر",
}

# ───────────────────────── دوال السحب ─────────────────────────
@st.cache_data(show_spinner=False, ttl=1800)
def live_search(query: str, country: str, n_hits: int = 15):
    """بحث حي في Google Play عن اسم التطبيق."""
    for attempt in range(3):
        try:
            res = search(query, lang=LANG, country=country, n_hits=n_hits)
            return res, None
        except Exception as e:  # noqa: BLE001
            err = str(e)
            time.sleep(1.2 * (attempt + 1))
    return [], err


@st.cache_data(show_spinner=False, ttl=3600)
def app_meta(app_id: str, country: str):
    try:
        d = gp_app(app_id, lang=LANG, country=country)
        return {"installs": d.get("installs"), "score": d.get("score"),
                "ratings": d.get("ratings"), "reviews_count": d.get("reviews"),
                "version": d.get("version"), "updated": d.get("lastUpdatedOn")}
    except Exception:  # noqa: BLE001
        return {}


@st.cache_data(show_spinner=False, ttl=3600)
def scrape_app(app_id: str, count: int, country: str, sort_name: str, stars):
    """سحب مراجعات تطبيق واحد مع إعادة المحاولة. تُرجع (قائمة، رسالة خطأ، زمن)."""
    sort = {"الأحدث": Sort.NEWEST, "الأكثر صلة": Sort.MOST_RELEVANT}[sort_name]
    t0, err, res = time.time(), None, []
    for attempt in range(3):
        try:
            res, _ = reviews(app_id, lang=LANG, country=country, sort=sort,
                             count=count, filter_score_with=stars)
            err = None
            break
        except Exception as e:  # noqa: BLE001
            err = str(e)
            time.sleep(1.5 * (attempt + 1))
    return res, err, round(time.time() - t0, 1)


# ───────────────────────── التنظيف وهندسة الميزات ─────────────────────────
_URL = re.compile(r"http\S+|www\.\S+")

def clean_text(t: str) -> str:
    t = _URL.sub(" ", str(t or ""))
    t = normalize(t)
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)          # تقليص الحروف المكررة
    t = re.sub(r"[^\w\s]", " ", t)                # إزالة الرموز والإيموجي
    return re.sub(r"\s+", " ", t).strip().lower()

def count_critical(clean: str) -> int:
    return sum(1 for w in CRIT_WORDS if w in clean)

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["raw"] = d["content"].fillna("").astype(str)
    d["clean"] = d["raw"].map(clean_text)
    d["len_chars"] = d["clean"].str.len()
    d["len_words"] = d["clean"].str.split().str.len().fillna(0).astype(int)
    d["n_exclaim"] = d["raw"].str.count("!")
    d["n_question"] = d["raw"].str.count(r"[؟?]")
    d["thumbs"] = pd.to_numeric(d["thumbsUpCount"], errors="coerce").fillna(0).astype(int)
    d["n_crit_words"] = d["clean"].map(count_critical)
    d["hour"] = pd.to_datetime(d["at"]).dt.hour
    return d

def build_dataset(all_rows: dict, arabic_only: bool):
    """دمج مراجعات كل التطبيقات في جدول موحد + تنظيف + المتغير المستهدف."""
    frames = []
    for name, rows in all_rows.items():
        if rows:
            f = pd.DataFrame(rows)
            f["app_name"] = name
            frames.append(f)
    if not frames:
        return pd.DataFrame(), {}
    df = pd.concat(frames, ignore_index=True)
    stats = {"قبل التنظيف": len(df)}
    df = df.drop_duplicates(subset="reviewId")
    stats["بعد حذف المكرر"] = len(df)
    df = df[df["content"].notna() & (df["content"].astype(str).str.strip() != "")]
    stats["بعد حذف الفارغ"] = len(df)
    if arabic_only:
        df = df[df["content"].astype(str).str.contains(r"[\u0600-\u06FF]")]
        stats["بعد إبقاء العربي فقط"] = len(df)
    df = make_features(df)
    df = df[df["len_chars"] > 0].copy()
    df["critical_is"] = (df["score"] <= 2).astype(int)
    stats["النهائي"] = len(df)
    return df.reset_index(drop=True), stats


# ───────────────────────── التدريب والمقارنة ─────────────────────────
def train_models(df: pd.DataFrame):
    X, y = df[FEATURES], df["critical_is"]
    if y.nunique() < 2 or y.value_counts().min() < 3 or len(df) < 30:
        return None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    models = {
        "الانحدار اللوجستي (LogisticRegression)": Pipeline([
            ("sc", StandardScaler()),
            ("m", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))]),
        "الغابة العشوائية (RandomForest)": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
    }
    rows, cms = [], {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        p = m.predict(Xte)
        rows.append({"النموذج": name,
                     "Accuracy": accuracy_score(yte, p),
                     "Precision": precision_score(yte, p, zero_division=0),
                     "Recall": recall_score(yte, p, zero_division=0),
                     "F1": f1_score(yte, p, zero_division=0)})
        cms[name] = confusion_matrix(yte, p, labels=[0, 1])
    res = pd.DataFrame(rows)
    best = res.sort_values(["Recall", "F1"], ascending=False).iloc[0]["النموذج"]
    rf = models["الغابة العشوائية (RandomForest)"]
    imp = pd.Series(rf.feature_importances_, index=[FEATURE_AR[f] for f in FEATURES]).sort_values()
    return {"models": models, "results": res, "best": best, "cms": cms, "imp": imp,
            "n_train": len(Xtr), "n_test": len(Xte)}


# ───────────────────────── تقرير Gemini ─────────────────────────
def get_api_key():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:  # noqa: BLE001
        return os.environ.get("GEMINI_API_KEY")

def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("app_name").agg(
        عدد_المراجعات=("score", "size"),
        متوسط_التقييم=("score", "mean"),
        نسبة_الشكاوى_الحرجة=("critical_is", "mean"),
        متوسط_طول_التعليق=("len_chars", "mean"),
    )
    g["نسبة_الشكاوى_الحرجة"] = (g["نسبة_الشكاوى_الحرجة"] * 100).round(1)
    g["متوسط_التقييم"] = g["متوسط_التقييم"].round(2)
    g["متوسط_طول_التعليق"] = g["متوسط_طول_التعليق"].round(0)
    return g

def critical_words_table(df: pd.DataFrame, top=10) -> pd.DataFrame:
    crit = df[df["critical_is"] == 1]
    out = {}
    for app, sub in crit.groupby("app_name"):
        out[app] = {w: int(sub["clean"].str.contains(w, regex=False).sum()) for w in CRIT_WORDS}
    t = pd.DataFrame(out).fillna(0).astype(int)
    if t.empty:
        return t
    t = t.loc[t.sum(axis=1).sort_values(ascending=False).index].head(top)
    return t

def generate_report(df: pd.DataFrame, main_app: str, api_key: str) -> str:
    from google import genai
    summ = summarize(df).to_string()
    samples = []
    for app, sub in df[df["critical_is"] == 1].groupby("app_name"):
        top = sub.sort_values(["thumbs", "n_crit_words"], ascending=False).head(8)
        lines = "\n".join(f"- ({int(r.score)}★) {r.raw[:220]}" for r in top.itertuples())
        samples.append(f"### {app}\n{lines}")
    prompt = f"""أنت محلل ذكاء تنافسي في القطاع المصرفي الفلسطيني.
التطبيق الأساسي (تطبيق شركتنا): «{main_app}». الباقي منافسون.
ملخص المقارنة:
{summ}

عينات من أهم الشكاوى الحرجة لكل تطبيق:
{chr(10).join(samples)}

اكتب تقريرًا تنفيذيًا بالعربية الفصحى المبسطة للإدارة العليا يتضمن:
1) ملخصًا تنفيذيًا (3-4 أسطر).
2) مقارنة أداء تطبيقنا بالمنافسين بالأرقام.
3) نقاط الضعف التقنية لدى كل منافس (من الشكاوى الفعلية فقط، دون اختلاق).
4) أبرز مشاكل تطبيقنا.
5) أولويات التطوير لتطبيقنا مرتبة (عاجل / قريب / لاحق) وكل بند مبرر.
6) تنبيهات ومخاطر على السمعة.
لا تذكر أي معلومة غير موجودة في البيانات أعلاه."""
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return resp.text


# ───────────────────────── حالة الجلسة ─────────────────────────
ss = st.session_state
ss.setdefault("pool", {})        # appId -> معلومات التطبيق
ss.setdefault("search_log", [])
ss.setdefault("df", None)
ss.setdefault("scrape_log", None)
ss.setdefault("clean_stats", None)
ss.setdefault("bundle", None)
ss.setdefault("main_app", None)
ss.setdefault("report", None)

# ───────────────────────── الشريط الجانبي ─────────────────────────
with st.sidebar:
    st.header("⚙️ إعدادات السحب")
    country = st.selectbox("متجر Google Play (الدولة)", ["ps", "jo", "ae", "us"], index=0,
                           help="الأصل «ps» (فلسطين). إن لم تظهر نتائج جرّب متجرًا آخر.")
    sort_name = st.selectbox("ترتيب المراجعات", ["الأحدث", "الأكثر صلة"])
    stars_label = st.selectbox("فلتر النجوم عند السحب", ["الكل", 1, 2, 3, 4, 5])
    stars = None if stars_label == "الكل" else int(stars_label)
    arabic_only = st.checkbox("إبقاء المراجعات التي تحتوي أحرفًا عربية فقط", value=False)
    st.caption("لغة السحب والواجهة: العربية.")

st.title("🏦 نظام الإنذار المبكر لتطبيقات البنوك الفلسطينية")
st.caption("بحث حي ← سحب مراجعات ← تنظيف وهندسة ميزات ← مقارنة نموذجين ← لوحة منافسين ← تقرير تنفيذي")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["1️⃣ البحث والاختيار", "2️⃣ سحب البيانات", "3️⃣ النماذج", "4️⃣ لوحة المقارنة والفرز", "5️⃣ التقرير والتصدير"])

# ───────────────────────── 1) البحث والاختيار ─────────────────────────
with tab1:
    st.subheader("ابحث عن تطبيقات البنوك")
    c1, c2 = st.columns([2, 2])
    with c1:
        preset = st.selectbox("اختيار سريع لبنك فلسطيني", ["— اختر —"] + list(BANK_PRESETS))
    with c2:
        free = st.text_input("أو اكتب اسم أي تطبيق", placeholder="مثال: بنك فلسطين")

    if st.button("🔎 ابحث", type="primary"):
        queries = []
        if free.strip():
            queries.append(free.strip())
        if preset != "— اختر —":
            queries += BANK_PRESETS[preset]
        if not queries:
            st.warning("اختر بنكًا أو اكتب اسم تطبيق أولًا.")
        for q in queries:
            res, err = live_search(q, country)
            if err and not res:
                st.error(f"تعذّر البحث عن «{q}»: {err}")
            for r in res:
                ss["pool"][r["appId"]] = {"appId": r["appId"], "title": r.get("title", r["appId"]),
                                          "developer": r.get("developer", ""),
                                          "score": r.get("score"), "icon": r.get("icon")}
            ss["search_log"].append((q, len(res)))
            if not res and not err:
                st.info(f"لا نتائج لـ «{q}» في متجر «{country}».")

    if ss["pool"]:
        st.markdown("**نتائج البحث المتراكمة** (يمكنك البحث عن عدة بنوك ثم الاختيار منها):")
        pool_df = pd.DataFrame(ss["pool"].values())[["title", "developer", "score", "appId"]]
        pool_df.columns = ["التطبيق", "المطوّر", "التقييم", "معرّف الحزمة"]
        st.dataframe(pool_df, use_container_width=True, hide_index=True)

        ids = list(ss["pool"])
        fmt = lambda i: f"{ss['pool'][i]['title']} — {ss['pool'][i]['developer']}"  # noqa: E731
        main_id = st.selectbox("التطبيق الأساسي (تطبيق شركتك)", ids, format_func=fmt)
        comp_ids = st.multiselect("التطبيقات المنافسة (من 2 إلى 4)",
                                  [i for i in ids if i != main_id], format_func=fmt, max_selections=4)
        n_reviews = st.slider("عدد المراجعات المطلوب سحبها لكل تطبيق", 100, 3000, 500, step=100)

        if len(comp_ids) < 2:
            st.info("اختر منافسَين على الأقل للمتابعة.")
        else:
            ss["selection"] = {"main": main_id, "comps": comp_ids, "n": n_reviews}
            meta_rows = []
            for i in [main_id] + comp_ids:
                m = app_meta(i, country)
                meta_rows.append({"التطبيق": ss["pool"][i]["title"],
                                  "التنزيلات": m.get("installs"), "التقييم العام": m.get("score"),
                                  "عدد التقييمات الكلي": m.get("ratings"), "الإصدار": m.get("version"),
                                  "آخر تحديث": m.get("updated")})
            st.markdown("**بيانات المتجر للتطبيقات المختارة** (للمقارنة بما سيُسحب فعليًا):")
            st.dataframe(pd.DataFrame(meta_rows), use_container_width=True, hide_index=True)
            st.success("جاهز للسحب — انتقل إلى تبويب «سحب البيانات».")

# ───────────────────────── 2) سحب البيانات ─────────────────────────
with tab2:
    st.subheader("السحب الآلي للمراجعات الحية")
    sel = ss.get("selection")
    if not sel:
        st.info("اختر التطبيق الأساسي والمنافسين من التبويب الأول.")
    else:
        names = {}
        for i in [sel["main"]] + sel["comps"]:
            t = ss["pool"][i]["title"]
            names[i] = t if t not in names.values() else f"{t} ({i})"
        st.write(f"سيتم سحب حتى **{sel['n']}** مراجعة لكل تطبيق من متجر «{country}» "
                 f"(ترتيب: {sort_name} — نجوم: {stars_label}).")

        if st.button("⬇️ ابدأ السحب", type="primary"):
            all_rows, log = {}, []
            prog = st.progress(0.0, text="بدء السحب…")
            ids = [sel["main"]] + sel["comps"]
            for k, i in enumerate(ids):
                prog.progress(k / len(ids), text=f"جارٍ سحب: {names[i]}")
                rows, err, secs = scrape_app(i, sel["n"], country, sort_name, stars)
                all_rows[names[i]] = rows
                if err and not rows:
                    status = f"❌ فشل: {err[:80]}"
                elif not rows:
                    status = "⚠️ لا توجد مراجعات"
                elif len(rows) < sel["n"]:
                    status = "⚠️ أقل من المطلوب (المتاح فقط)"
                else:
                    status = "✅ مكتمل"
                log.append({"التطبيق": names[i], "المطلوب": sel["n"], "المسحوب": len(rows),
                            "الزمن (ث)": secs, "الحالة": status})
            prog.progress(1.0, text="اكتمل السحب")
            ss["scrape_log"] = pd.DataFrame(log)
            df, stats = build_dataset(all_rows, arabic_only)
            ss["df"], ss["clean_stats"] = df, stats
            ss["main_app"] = names[sel["main"]]
            ss["bundle"], ss["report"] = None, None

        if ss["scrape_log"] is not None:
            st.markdown("**سجل السحب**")
            st.dataframe(ss["scrape_log"], use_container_width=True, hide_index=True)
            failed = ss["scrape_log"]["المسحوب"].eq(0).sum()
            if failed:
                st.warning(f"{failed} تطبيق/تطبيقات لم تُرجع مراجعات. جرّب متجرًا آخر من الشريط الجانبي "
                           "أو أزل فلتر النجوم أو غيّر الترتيب.")
        if ss["df"] is not None and len(ss["df"]):
            st.markdown("**مسار التنظيف** (عدد الصفوف في كل مرحلة)")
            st.dataframe(pd.DataFrame([ss["clean_stats"]]), use_container_width=True, hide_index=True)
            cols = ["app_name", "score", "critical_is", "raw", "clean"] + FEATURES
            st.markdown("**الجدول الموحد بعد هندسة الميزات**")
            st.dataframe(ss["df"][cols].head(200), use_container_width=True, hide_index=True)
            st.markdown("**توزيع المتغير المستهدف** (critical_is = 1 للتقييم ≤ 2 نجمة)")
            dist = ss["df"].groupby("app_name")["critical_is"].agg(["size", "sum"])
            dist.columns = ["عدد المراجعات", "عدد الشكاوى الحرجة"]
            st.dataframe(dist, use_container_width=True)
            st.download_button("⬇️ تحميل البيانات المنظفة CSV",
                               ss["df"].drop(columns=["userImage"], errors="ignore")
                               .to_csv(index=False).encode("utf-8-sig"),
                               "banks_reviews_clean.csv", "text/csv")
        elif ss["df"] is not None:
            st.error("لم تتوفر بيانات صالحة بعد التنظيف.")

# ───────────────────────── 3) النماذج ─────────────────────────
with tab3:
    st.subheader("المقارنة العلمية بين الخوارزميتين")
    df = ss["df"]
    if df is None or df.empty:
        st.info("اسحب البيانات أولًا.")
    else:
        if st.button("🧠 درّب النموذجين", type="primary"):
            with st.spinner("جارٍ التدريب…"):
                ss["bundle"] = train_models(df)
            if ss["bundle"] is None:
                st.error("البيانات غير كافية: نحتاج 30 مراجعة على الأقل ومن كل فئة (حرجة/غير حرجة) 3 أمثلة على الأقل. "
                         "زِد عدد المراجعات أو اسحب تطبيقات أخرى.")
        b = ss["bundle"]
        if b:
            st.caption(f"تدريب: {b['n_train']} — اختبار: {b['n_test']} (تقسيم طبقي، random_state=42)")
            st.dataframe(b["results"].style.format({c: "{:.3f}" for c in ["Accuracy", "Precision", "Recall", "F1"]}),
                         use_container_width=True, hide_index=True)
            st.success(f"✅ النموذج المعتمد تلقائيًا (الأعلى Recall): **{b['best']}**")
            st.info("لماذا Recall؟ في رصد الشكاوى الحرجة، تفويت شكوى حقيقية (سلبي كاذب) أخطر على البنك "
                    "من إنذار زائد؛ لذلك نُفضّل الاستدعاء على الدقة الكلية خصوصًا مع عدم توازن الفئات.")
            c1, c2 = st.columns(2)
            for col, (name, cm) in zip([c1, c2], b["cms"].items()):
                with col:
                    st.markdown(f"**مصفوفة الارتباك — {name}**")
                    st.dataframe(pd.DataFrame(cm, index=["فعلي: غير حرج", "فعلي: حرج"],
                                              columns=["متوقع: غير حرج", "متوقع: حرج"]))
            st.markdown("**أهم المتغيرات تأثيرًا (Random Forest)**")
            st.bar_chart(b["imp"], horizontal=True)

# ───────────────────────── 4) اللوحة والفرز ─────────────────────────
with tab4:
    df = ss["df"]
    if df is None or df.empty:
        st.info("اسحب البيانات أولًا.")
    else:
        summ = summarize(df)
        main = ss["main_app"]
        comps = summ.drop(index=main, errors="ignore")
        st.subheader("بطاقات المقارنة")
        cols = st.columns(len(summ))
        for col, (name, r) in zip(cols, summ.iterrows()):
            with col:
                st.markdown(f"**{'⭐ ' if name == main else ''}{name}**")
                st.metric("متوسط التقييم", f"{r['متوسط_التقييم']:.2f}")
                st.metric("الشكاوى الحرجة", f"{r['نسبة_الشكاوى_الحرجة']:.1f}%")
                st.metric("عدد المراجعات", int(r["عدد_المراجعات"]))

        if main in summ.index and len(comps):
            diff = summ.loc[main, "نسبة_الشكاوى_الحرجة"] - comps["نسبة_الشكاوى_الحرجة"].mean()
            if diff > 5:
                st.error(f"🚨 إنذار: نسبة الشكاوى الحرجة في تطبيقنا أعلى من متوسط المنافسين بـ {diff:.1f} نقطة مئوية.")
            elif diff > 0:
                st.warning(f"⚠️ نسبة الشكاوى الحرجة أعلى قليلًا من المنافسين ({diff:.1f} نقطة).")
            else:
                st.success(f"✅ نسبة الشكاوى الحرجة أقل من متوسط المنافسين بـ {abs(diff):.1f} نقطة.")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**متوسط التقييم**")
            st.bar_chart(summ["متوسط_التقييم"])
        with c2:
            st.markdown("**نسبة الشكاوى الحرجة %**")
            st.bar_chart(summ["نسبة_الشكاوى_الحرجة"])

        st.markdown("**أكثر كلمات الأعطال تكرارًا داخل الشكاوى الحرجة (لكل تطبيق)**")
        st.dataframe(critical_words_table(df), use_container_width=True)

        st.divider()
        st.subheader("🩺 اختبار تعليق جديد (فرز لحظي)")
        b = ss["bundle"]
        if not b:
            st.info("درّب النماذج من التبويب الثالث لتفعيل الفرز اللحظي.")
        else:
            with st.form("triage"):
                txt = st.text_area("نص التعليق", placeholder="مثال: التطبيق ما بشتغل وبعلق عند تسجيل الدخول!!")
                c1, c2 = st.columns(2)
                likes = c1.number_input("عدد الإعجابات", 0, 10000, 0)
                hour = c2.slider("ساعة النشر", 0, 23, 12)
                go = st.form_submit_button("احسب الخطورة")
            if go:
                if not txt.strip():
                    st.warning("اكتب نص التعليق أولًا.")
                else:
                    row = pd.DataFrame([{"content": txt, "thumbsUpCount": likes,
                                         "at": pd.Timestamp(2026, 1, 1, hour)}])
                    f = make_features(row)
                    model = b["models"][b["best"]]
                    proba = float(model.predict_proba(f[FEATURES])[0][list(model.classes_).index(1)])
                    st.metric("احتمال أن يكون التعليق حرجًا", f"{proba*100:.1f}%")
                    st.caption(f"النموذج المستخدم: {b['best']}")
                    hits = [(k, r) for k, (ws, r) in REC_CATEGORIES.items()
                            if any(w in f.loc[0, "clean"] for w in ws)]
                    if proba >= 0.7:
                        st.error("🔴 خطورة عالية — صعّد التعليق فورًا لفريق الدعم والتطوير.")
                    elif proba >= 0.4:
                        st.warning("🟠 خطورة متوسطة — تابعه خلال 24 ساعة.")
                    else:
                        st.success("🟢 خطورة منخفضة — رد اعتيادي.")
                    if hits and proba >= 0.4:
                        st.markdown("**توصيات إدارية مقترحة:**")
                        for k, r in hits:
                            st.markdown(f"- **{k}:** {r}")

# ───────────────────────── 5) التقرير والتصدير ─────────────────────────
with tab5:
    df = ss["df"]
    if df is None or df.empty:
        st.info("اسحب البيانات أولًا.")
    else:
        st.subheader("التقرير التنفيذي بواسطة Gemini 2.5 Flash")
        key = get_api_key()
        if not key:
            st.warning("لم يُضبط المفتاح GEMINI_API_KEY في Secrets (أو متغير بيئة).")
        if st.button("📝 ولّد التقرير", type="primary", disabled=not key):
            with st.spinner("Gemini يكتب التقرير…"):
                try:
                    ss["report"] = generate_report(df, ss["main_app"], key)
                except Exception as e:  # noqa: BLE001
                    st.error(f"تعذّر توليد التقرير: {e}")
        if ss["report"]:
            st.markdown(ss["report"])
            st.download_button("⬇️ تحميل التقرير TXT", ss["report"].encode("utf-8"),
                               "executive_report.txt", "text/plain")
        st.download_button("⬇️ تحميل البيانات المنظفة CSV",
                           df.drop(columns=["userImage"], errors="ignore").to_csv(index=False).encode("utf-8-sig"),
                           "banks_reviews_clean.csv", "text/csv", key="csv2")
