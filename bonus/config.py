from pathlib import Path

# Shared constants for the bonus CLI and the bonus Streamlit dashboard.
DATASET_PATH = Path(__file__).resolve().parents[1] / "cleaned_dataset.csv"
OPENAI_MODEL = "gpt-4o-mini"
TARGET_COL = "Average delay of all trains at arrival"
