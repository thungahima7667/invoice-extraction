import glob
import os

import pandas as pd
from tqdm import tqdm

import config
from extractors.gemini_extractor import GeminiExtractor
from extractors.tesseract_extractor import TesseractExtractor


KEYS = [
    "Seller Name",
    "Seller Tax ID",
    "Client Name",
    "Client Tax ID",
    "Invoice Number",
    "Invoice Date",
    "Net Worth",
    "VAT",
    "Gross Worth",
]


def main():
    print("Initializing extractors...")

    pipeline_a = None
    pipeline_a_name = "Tesseract OCR + Rules"
    gemini_extractor = None

    try:
        pipeline_a = TesseractExtractor()
        print("Tesseract OCR + Rules initialized.")
    except Exception as exc:
        print(f"Tesseract initialization warning: {exc}")

    try:
        gemini_extractor = GeminiExtractor()
        print("Gemini 1.5 Flash initialized.")
    except Exception as exc:
        print(f"Gemini initialization warning: {exc}")

    if not pipeline_a and not gemini_extractor:
        print("Both extractors failed to initialize. Please check your environment setup.")
        return

    image_dir = config.IMAGE_DIR
    if not os.path.exists(image_dir):
        print(f"Image directory '{image_dir}' not found.")
        print("Please create the folder, add the Kaggle dataset images, or update IMAGE_DIR in .env.")
        return

    image_paths = (
        glob.glob(os.path.join(image_dir, "*.jpg"))
        + glob.glob(os.path.join(image_dir, "*.png"))
        + glob.glob(os.path.join(image_dir, "*.jpeg"))
    )

    if not image_paths:
        print(f"No images found in {image_dir}")
        return

    print(f"\nFound {len(image_paths)} images. Starting extraction pipeline...\n")

    cols = ["Filename", "Pipeline"] + KEYS
    all_results = []

    for img_path in tqdm(image_paths, desc="Processing invoices"):
        filename = os.path.basename(img_path)

        if pipeline_a:
            result = pipeline_a.extract(img_path)
            result["Filename"] = filename
            result["Pipeline"] = pipeline_a_name
            all_results.append(result)

        if gemini_extractor:
            result = gemini_extractor.extract(img_path)
            result["Filename"] = filename
            result["Pipeline"] = "Gemini 1.5 Flash"
            all_results.append(result)

    df = pd.DataFrame(all_results)
    if df.empty:
        print("No results extracted.")
        return

    df = df[cols]
    df.to_csv(config.OUTPUT_FILE, index=False)
    print(f"\nSaved extraction results to {config.OUTPUT_FILE}")

    if pipeline_a and gemini_extractor:
        comparison_df = build_comparison(df, pipeline_a_name)
        comparison_df.to_csv(config.COMPARISON_FILE, index=False)
        print(f"Saved comparison report to {config.COMPARISON_FILE}")

        avg_match = comparison_df["Match Rate (%)"].mean()
        print(f"\nSummary: Average match rate between Pipeline A and Pipeline B: {avg_match:.2f}%")


def build_comparison(df, pipeline_a_name):
    comparison_rows = []

    for filename, group in df.groupby("Filename"):
        if len(group) != 2:
            continue

        pipeline_a_row = group[group["Pipeline"] == pipeline_a_name].iloc[0]
        gemini_row = group[group["Pipeline"] == "Gemini 1.5 Flash"].iloc[0]

        comparison_row = {"Filename": filename}
        match_count = 0

        for key in KEYS:
            val_a = normalize_for_compare(pipeline_a_row[key])
            val_b = normalize_for_compare(gemini_row[key])
            is_match = val_a == val_b

            if is_match and val_a != "none":
                match_count += 1

            comparison_row[f"{key} ({pipeline_a_name})"] = pipeline_a_row[key]
            comparison_row[f"{key} (Gemini)"] = gemini_row[key]
            comparison_row[f"{key} Match"] = is_match

        comparison_row["Total Valid Matches"] = match_count
        comparison_row["Match Rate (%)"] = round((match_count / len(KEYS)) * 100, 2)
        comparison_rows.append(comparison_row)

    return pd.DataFrame(comparison_rows)


def normalize_for_compare(value):
    if pd.isna(value) or value == "":
        return "none"
    return str(value).strip().lower()


if __name__ == "__main__":
    main()
