import re
import pytesseract
from PIL import Image
from .base import BaseExtractor


class TesseractExtractor(BaseExtractor):
    """Pipeline A: Classical OCR (Tesseract) + coordinate-aware rules-based parsing.

    Runs entirely locally with no API keys. Uses word bounding boxes from
    Tesseract TSV output to split the side-by-side Seller/Client columns,
    then applies regex rules anchored on the dataset's invoice layout
    (Invoice no / Date of issue / Seller / Client / Tax Id / Total row).
    """

    DATE_RE = re.compile(r"\b(\d{2}/\d{2}/\d{4})\b")
    TAX_ID_RE = re.compile(r"\b(\d{3}-\d{2}-\d{4})\b")
    AMOUNT_RE = re.compile(r"\$\s*((?:\d[\d\s]*),\d{2})")

    def extract(self, image_path: str) -> dict:
        result = {
            "Seller Name": None,
            "Seller Tax ID": None,
            "Client Name": None,
            "Client Tax ID": None,
            "Invoice Number": None,
            "Invoice Date": None,
            "Net Worth": None,
            "VAT": None,
            "Gross Worth": None,
        }

        try:
            img = Image.open(image_path)
            data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
            lines = self._group_lines(data)
            self._parse(lines, result)
        except Exception as e:
            print(f"Tesseract Extraction Error for {image_path}: {e}")

        return result

    @staticmethod
    def _group_lines(data):
        """Group OCR words into visual lines, keeping each word's x position."""
        lines = {}
        for i in range(len(data["text"])):
            word = data["text"][i].strip()
            if not word:
                continue
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            lines.setdefault(key, {"top": data["top"][i], "words": []})
            lines[key]["words"].append((data["left"][i], word))

        ordered = sorted(lines.values(), key=lambda l: l["top"])
        for line in ordered:
            line["words"].sort()
            line["text"] = " ".join(w for _, w in line["words"])
        return ordered

    def _parse(self, lines, result):
        # Locate the x boundary between the Seller and Client columns
        client_x = None
        for line in lines:
            for x, word in line["words"]:
                if word.rstrip(":").lower() == "client":
                    client_x = x
                    break
            if client_x is not None:
                break

        seller_header_top = None
        items_top = None
        dates = []    # (top, value) — invoice date is the topmost date on the page
        amounts = []  # (top, x, value) — $-prefixed values appear only in the Total row
        for line in lines:
            text = line["text"]
            low = text.lower()

            if result["Invoice Number"] is None:
                m = re.search(r"invoice\s*no\D*(\d+)", low)
                if m:
                    result["Invoice Number"] = m.group(1)

            for m in self.DATE_RE.finditer(text):
                dates.append((line["top"], m.group(1)))

            if seller_header_top is None and low.startswith("seller"):
                seller_header_top = line["top"]
            if items_top is None and re.match(r"^items\b", low):
                items_top = line["top"]

            # Tax Ids: assign by column using x position
            for m in self.TAX_ID_RE.finditer(text):
                pos = text.index(m.group(1))
                x = self._x_at(line, pos)
                if client_x is not None and x >= client_x - 20:
                    if result["Client Tax ID"] is None:
                        result["Client Tax ID"] = m.group(1)
                elif result["Seller Tax ID"] is None:
                    result["Seller Tax ID"] = m.group(1)

            for m in self.AMOUNT_RE.finditer(text):
                amounts.append((line["top"], self._x_at(line, m.start()), m.group(1).strip()))

        if dates:
            result["Invoice Date"] = min(dates)[1]

        # Total row: net worth, VAT, gross worth read left to right
        if len(amounts) >= 3:
            total_row = sorted(amounts)[-3:]
            total_row.sort(key=lambda a: a[1])
            result["Net Worth"], result["VAT"], result["Gross Worth"] = (
                a[2] for a in total_row
            )

        # Seller/Client names: first line below the Seller:/Client: headers,
        # split into columns at client_x
        if seller_header_top is not None:
            for line in lines:
                if not (seller_header_top < line["top"] and
                        (items_top is None or line["top"] < items_top)):
                    continue
                if "tax id" in line["text"].lower():
                    break
                left_words = [w for x, w in line["words"]
                              if client_x is None or x < client_x - 20]
                right_words = [w for x, w in line["words"]
                               if client_x is not None and x >= client_x - 20]
                if result["Seller Name"] is None and left_words:
                    result["Seller Name"] = " ".join(left_words)
                if result["Client Name"] is None and right_words:
                    result["Client Name"] = " ".join(right_words)
                if result["Seller Name"] and result["Client Name"]:
                    break

    @staticmethod
    def _x_at(line, char_pos):
        """Approximate the x coordinate of the word containing char position."""
        count = 0
        for x, word in line["words"]:
            count += len(word) + 1
            if char_pos < count:
                return x
        return line["words"][-1][0]
