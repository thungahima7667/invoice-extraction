# Invoice Extraction System

This project is a Python-based system that extracts key fields from invoice images using two independent approaches and validates the results.

## Dataset

**Kaggle:** [High Quality Invoice Images for OCR](https://www.kaggle.com/datasets/osamahosamabdellatif/high-quality-invoice-images-for-ocr)

The system uses invoice images from `batch_1 > batch_1 > batch1_1`, covering `batch1-0331` through `batch1-0381`.

## Two-Pipeline Approach

To satisfy the requirement for meaningfully different extraction techniques, each invoice is processed through two distinct pipelines.

### 1. Pipeline A: Tesseract OCR + Rules

* **Methodology:** Classical OCR with coordinate-aware, rules-based parsing.
* **Why it is different:** This pipeline uses Tesseract word bounding boxes and deterministic parsing rules to extract invoice fields from the page layout. It runs locally and does not depend on a generative model.

### 2. Pipeline B: Google Gemini Flash

* **Methodology:** Multimodal vision-language extraction.
* **Why it is different:** This pipeline sends the invoice image to a vision-language model with a structured prompt and asks it to infer the required fields directly from the image.

**Validation strategy:** The outputs from both pipelines are compared field by field in `comparison_report.csv`.

## Extracted Fields

- Seller Name
- Seller Tax ID
- Client Name
- Client Tax ID
- Invoice Number
- Invoice Date
- Net Worth
- VAT
- Gross Worth

## Setup

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Configure environment:

   ```bash
   cp .env.example .env
   ```

   Required key:

   - `GEMINI_API_KEY`: Google Gemini API key.

3. Prepare dataset:

   Download the Kaggle dataset and place the invoice images in `./images`, or update `IMAGE_DIR` in `.env`.

## Running

```bash
python main.py
```

## Deliverables

- `output.csv`: Final extracted fields from both pipelines.
- `comparison_report.csv`: Side-by-side comparison of Pipeline A and Pipeline B, including match flags and match rate.

## Results Summary

The included run produced an average field match rate of about **72.1%**. Most non-matches are formatting differences rather than extraction failures, especially for currency values such as `1 612,50` versus `1612.50`.

The two-pipeline design satisfies the assignment requirement for independent extraction approaches. A production version should add a normalization step for dates, invoice numbers, and currency values before calculating match rates.
