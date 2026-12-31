import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Thyroid Dashboard", layout="centered")
st.title("Thyroid Dashboard")

try:
    df = pd.read_csv("thyroidDF.csv")
    saved = joblib.load("thyroid_model.pkl")
except FileNotFoundError as e:
    st.error(f"File not found: {e.filename}. Run the notebook first, in this same folder.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Data", "Models", "Predict"])

with tab1:
    st.metric("Records", len(df))
    st.subheader("Patients by sex")
    st.bar_chart(df["sex"].value_counts())
    st.subheader("Age groups")
    ages = df.loc[df["age"] <= 100, "age"]
    st.bar_chart((ages // 10 * 10).value_counts().sort_index())

with tab2:
    st.write(f"Best model: **{saved['name']}**")
    st.dataframe(saved["results"], hide_index=True)
    st.bar_chart(saved["results"].set_index("Model")["Macro F1"])

with tab3:
    age = st.number_input("Age", 1, 100, 45)
    sex = st.selectbox("Sex", ["F", "M"])
    values = {"age": age}
    for col in ["TSH", "T3", "TT4", "T4U", "FTI"]:
        values[col] = st.number_input(col, 0.0, 900.0, float(saved["medians"][col]))

    # Yes/no questions, taken from the columns the model learned
    flags = [f[:-2] for f in saved["features"] if f.endswith("_t")]
    yes = st.multiselect("Tick anything that applies", flags)

    if st.button("Predict", use_container_width=True):
        row = dict(values)
        row[f"sex_{sex}"] = 1
        for flag in flags:
            row[f"{flag}_{'t' if flag in yes else 'f'}"] = 1
        new = pd.DataFrame([row]).reindex(columns=saved["features"], fill_value=0)
        num = list(saved["medians"].index)
        new[num] = saved["scaler"].transform(new[num])
        st.success(f"Prediction: {saved['model'].predict(new)[0]}")
        st.caption("For learning only. This is not a medical diagnosis.")
