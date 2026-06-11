import os
from datetime import date
from dotenv import load_dotenv

load_dotenv(override=True)

# Google Generative AI config
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Application config
IMAGE_DIR = os.getenv("IMAGE_DIR", "images/")
RUN_DATE = date.today().isoformat()
OUTPUT_FILE = "output.csv"
COMPARISON_FILE = "comparison_report.csv"
