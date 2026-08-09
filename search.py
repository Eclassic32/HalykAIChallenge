import sys
from pathlib import Path

import pymupdf

import ocr

# ==========================
# Configuration
# ==========================

PDF_FOLDER = r"./documents"

MAIN_PHRASES = [
    "Taraz Cement",
]

BAD_FILES_PHRASES = [
    "НЕДЕЙСТВУЮЩАЯ РЕДАКЦИЯ",
    "НЕ ЯВЛЯЕТСЯ ОКОНЧАТЕЛЬНОЙ ПОЗИЦИЕЙ АУДИТОРА"
]

CASE_SENSITIVE = False

# ==========================


def extract_text_from_pdf(pdf_path):
    """Extract all text from a PDF."""
    text = []

    try:
        with pymupdf.open(pdf_path) as doc:
            for page in doc:
                text.append(page.get_text())
    except Exception as e:
        print(f"Error reading {pdf_path.name}: {e}")
        return ""

    return "\n".join(text)


def find_matches(text, phrases):
    """Return phrases found in text."""
    if not CASE_SENSITIVE:
        text = text.lower()
        phrases = [p.lower() for p in phrases]

    return [phrase for phrase in phrases if phrase in text]

def print_results(results, name="Results"):
    print("\n" + "=" * 60)
    print(name)

    if not results:
        print("No matching PDFs found.")
        return

    for filename, matches in results:
        print(f"\n{PDF_FOLDER}/{filename}")
        for phrase in matches:
            print(f"  ✓ {phrase}")
    print("\n" + "=" * 60)
    

def search_pdfs(pdf_files, phrases, enable_ocr=True):
    results = []
    for pdf in pdf_files:
        sys.stdout.write("\r" + f"Scanning: {pdf.name}" + " " * 10)

        text = extract_text_from_pdf(pdf)
        if enable_ocr:
            text += " ".join(ocr.OCR_image(img) for img in ocr.get_img_from_PDF(pdf))

        matches = find_matches(text, phrases)

        if matches:
            results.append((pdf.name, matches))

    return results

def search_txt_files(txt_files, phrases):
    results = []
    for txt in txt_files:
        sys.stdout.write("\r" + f"Scanning: {txt.name}" + " " * 10)

        try:
            with open(txt, "r", encoding="utf-8") as f:
                text = f.read()
        except Exception as e:
            print(f"Error reading {txt.name}: {e}")
            continue

        matches = find_matches(text, phrases)

        if matches:
            results.append((txt.name, matches))

    return results

def init_files(pdf_folder):
    pdf_files = list(Path(pdf_folder).glob("*.pdf"))
    if not pdf_files:
        print("No PDF files found.")
        return

    bad_files = search_pdfs(pdf_files, BAD_FILES_PHRASES, False)
    print_results(bad_files, name="Bad Files")
    for pdf, _ in bad_files:
        pdf_files.remove(Path(pdf_folder) / pdf)

    return pdf_files

def main():
    pdf_files = init_files(PDF_FOLDER)
    if not pdf_files:
        return

    results = search_pdfs(pdf_files, MAIN_PHRASES)
    print_results(results, name="Matching PDFs")


if __name__ == "__main__":
    main()