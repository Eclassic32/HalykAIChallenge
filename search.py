import sys
from pathlib import Path

import pymupdf

# ==========================
# Configuration
# ==========================

PDF_FOLDER = r"C:\Users\pc\Downloads\agentic-bank-public\documents"

MAIN_PHRASES = [
    "ACC-7802",
]

BAD_FILES_PHRASES = [
    "НЕДЕЙСТВУЮЩАЯ РЕДАКЦИЯ"
]

CASE_SENSITIVE = False

# ==========================


def extract_text(pdf_path):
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

def search_pdfs(pdf_files, phrases):
    results = []
    for pdf in pdf_files:
        sys.stdout.write("\r" + f"Scanning: {pdf.name}" + " " * 10)

        text = extract_text(pdf)
        matches = find_matches(text, phrases)

        if matches:
            results.append((pdf.name, matches))

    return results

def init_files():
    pdf_files = list(Path(PDF_FOLDER).glob("*.pdf"))
    if not pdf_files:
        print("No PDF files found.")
        return

    bad_files = search_pdfs(pdf_files, BAD_FILES_PHRASES)
    # print_results(bad_files, name="Bad Files")
    for pdf, _ in bad_files:
        pdf_files.remove(pdf)

    return pdf_files

def main():
    pdf_files = init_files()
    if not pdf_files:
        return

    results = search_pdfs(pdf_files, MAIN_PHRASES)
    print_results(results, name="Matching PDFs")


if __name__ == "__main__":
    main()