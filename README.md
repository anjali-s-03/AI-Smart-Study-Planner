# AI-Based Smart Study Planner

A beginner-friendly Machine Learning project. It predicts subject priority (High, Medium, Low) from days until exam, subject difficulty, and confidence. It then distributes the student's available study time using a simple weighted calculation.

## Files
- `app.py` — Streamlit app and Decision Tree model
- `study_planner_training_data.csv` — synthetic example training dataset
- `requirements.txt` — Python dependencies
- `Project_Report.pdf` — project report

## Run locally
1. Install Python 3.10 or later.
2. Open a terminal in this folder.
3. Install packages: `pip install -r requirements.txt`
4. Start app: `streamlit run app.py`
5. Open the local URL printed in the terminal (normally http://localhost:8501).

## Important dataset note
The included dataset is synthetic and generated for this educational demonstration. It is not collected from real students. Model accuracy only measures agreement with the labels in this sample dataset and should not be interpreted as real-world predictive accuracy.

## GitHub submission
Create a new **public** repository on GitHub, for example `ai-smart-study-planner`. Upload the four required files: `app.py`, `study_planner_training_data.csv`, `requirements.txt`, and `Project_Report.pdf`. You may also upload this README. Check that the repository is public, then copy its URL for submission.
