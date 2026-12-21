import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="AI Smart Study Planner", page_icon="📚", layout="centered")

st.title("📚 AI-Based Smart Study Planner")
st.write("Create a simple study plan based on your exam dates, subject difficulty and confidence.")
st.info("Learning project: the model is trained on a sample synthetic dataset. Its suggestions are for practice and should be adjusted to your real needs.")

@st.cache_resource
def train_priority_model():
    data = pd.read_csv("study_planner_training_data.csv")
    features = ["days_until_exam", "subject_difficulty_1_to_5", "confidence_1_to_5"]
    X = data[features]
    y = data["priority"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = DecisionTreeClassifier(max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    return model, accuracy, data

model, test_accuracy, training_data = train_priority_model()

st.subheader("1. Your study time")
available_hours = st.number_input("How many hours can you study today?", min_value=1.0, max_value=16.0, value=4.0, step=0.5)
st.caption("Enter up to three subjects for this beginner version.")

st.subheader("2. Add your subjects")
subjects = []
defaults = [
    ("Data Structures", 7, 3, 2),
    ("Operating Systems", 14, 4, 3),
    ("Computer Networks", 21, 2, 4)
]
for i, (name, days, diff, conf) in enumerate(defaults, start=1):
    with st.expander(f"Subject {i}", expanded=(i == 1)):
        subject_name = st.text_input("Subject name", value=name, key=f"name_{i}")
        c1, c2, c3 = st.columns(3)
        with c1:
            days_left = st.number_input("Days to exam", min_value=1, max_value=365, value=days, key=f"days_{i}")
        with c2:
            difficulty = st.select_slider("Difficulty", options=[1,2,3,4,5], value=diff, key=f"diff_{i}", help="1 = easy, 5 = very difficult")
        with c3:
            confidence = st.select_slider("Confidence", options=[1,2,3,4,5], value=conf, key=f"conf_{i}", help="1 = low confidence, 5 = high confidence")
        subjects.append({
            "Subject": subject_name.strip() or f"Subject {i}",
            "days_until_exam": int(days_left),
            "subject_difficulty_1_to_5": int(difficulty),
            "confidence_1_to_5": int(confidence)
        })

if st.button("Generate my study plan", type="primary", use_container_width=True):
    input_df = pd.DataFrame(subjects)
    features = ["days_until_exam", "subject_difficulty_1_to_5", "confidence_1_to_5"]
    input_df["Priority"] = model.predict(input_df[features])
    priority_weight = {"High": 3, "Medium": 2, "Low": 1}
    input_df["Weight"] = input_df["Priority"].map(priority_weight) * (
        0.7 + input_df["subject_difficulty_1_to_5"] / 5
    )
    input_df["Suggested hours"] = available_hours * input_df["Weight"] / input_df["Weight"].sum()
    input_df["Suggested hours"] = input_df["Suggested hours"].round(1)
    # Keep rounded allocations aligned with the available time.
    if len(input_df):
        difference = round(available_hours - input_df["Suggested hours"].sum(), 1)
        input_df.loc[input_df["Suggested hours"].idxmax(), "Suggested hours"] += difference
    input_df = input_df.sort_values(
        by=["Priority", "days_until_exam"],
        key=lambda s: s.map({"High": 0, "Medium": 1, "Low": 2}) if s.name == "Priority" else s
    )
    st.subheader("Your suggested study plan")
    st.dataframe(input_df[["Subject", "Priority", "days_until_exam", "Suggested hours"]].rename(
        columns={"days_until_exam": "Days until exam"}
    ), use_container_width=True, hide_index=True)
    st.success(f"Your available {available_hours:g} study hours have been distributed across the subjects.")
    st.bar_chart(input_df.set_index("Subject")["Suggested hours"])
    st.caption("Priority is predicted by the Decision Tree model. Study-hour allocation is a simple weighted calculation using the predicted priority and subject difficulty.")
    csv = input_df[["Subject", "Priority", "days_until_exam", "Suggested hours"]].to_csv(index=False).encode("utf-8")
    st.download_button("Download study plan (CSV)", data=csv, file_name="my_study_plan.csv", mime="text/csv")

with st.expander("About the machine-learning model"):
    st.write("The app uses a Decision Tree Classifier. It learns from example rows in the included CSV file and predicts a subject priority: High, Medium or Low.")
    st.write(f"Test accuracy on the held-out sample data: {test_accuracy:.1%}. This measures agreement with labels in the synthetic dataset, not real student outcomes.")
    st.write(f"Training records: {len(training_data)}.")
    st.write("Inputs: days until exam, subject difficulty (1–5), and confidence (1–5).")
