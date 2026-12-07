# Streamlit app – Exam Question Difficulty Suggestion Tool
# Run:  pip install streamlit scikit-learn pandas joblib
#       streamlit run app.py      (keep adaboost_difficulty_model.pkl in the same folder)
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Question Difficulty Suggester", page_icon="📝")

@st.cache_resource
def load_model():
    return joblib.load("adaboost_difficulty_model.pkl")

model = load_model()

st.title("📝 Exam Question Difficulty Suggester")
st.caption("AdaBoost classifier (shallow decision trees) trained on 500 past questions.")

with st.sidebar:
    st.header("Question details")
    marks = st.slider("Marks", 1, 10, 5)
    time_min = st.number_input("Expected solving time (minutes)", 1, 45, 12)
    concepts = st.slider("Number of concepts covered", 1, 6, 2)
    pct = st.number_input("Estimated % students answering correctly", 5, 98, 50,
                          help="From earlier exams; for a new question, estimate it from similar questions.")
    go = st.button("Suggest difficulty", type="primary")

if go:
    x = pd.DataFrame([[marks, time_min, concepts, pct]],
                     columns=["marks", "expected_time_min", "concepts_covered", "percent_correct"])
    proba = model.predict_proba(x)[0]
    probs = pd.Series(proba, index=model.classes_).reindex(["Easy", "Medium", "Hard"])
    level = probs.idxmax()

    st.subheader(f"Suggested level: {level}")
    st.bar_chart(probs)
    for lvl, p in probs.items():
        st.write(f"**{lvl}**: {p:.1%}")
        st.progress(float(p))
    if probs.max() < 0.55:
        st.warning("Low confidence – the question sits between levels. Review it carefully.")
else:
    st.info("Set the question details in the sidebar and click **Suggest difficulty**.")

st.divider()
st.caption("⚠️ This is only a suggestion. The final difficulty level must be set by the subject expert.")
st.caption("Created by Hemanshu Jivnani")
