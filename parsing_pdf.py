import re

import ocr
import search
from pathlib import Path

PDF_FOLDER = r"./documents"
OUTPUT_FOLDER = Path("parsed")

BAD_FILES_PHRASES = [
    "НЕДЕЙСТВУЮЩАЯ РЕДАКЦИЯ",
    "НЕ ЯВЛЯЕТСЯ ОКОНЧАТЕЛЬНОЙ ПОЗИЦИЕЙ АУДИТОРА"
]

def parse_ocr_to_txt(pdf):
    print("\r" + f"Scanning: {pdf.name}" + " " * 10)
    images = ocr.get_img_from_PDF(pdf)

    all_text = []
    for image in images:
        ocr_text = ocr.OCR_image(image)
        if isinstance(ocr_text, bytes):
            ocr_text = ocr_text.decode("utf-8")
        all_text.append(ocr_text)

    return "\n".join(all_text)

def save_pdf_as_txt():
    pdf_files = search.init_files(PDF_FOLDER)
    txt_files = []
    for pdf in pdf_files:
        parsed_texts = search.extract_text_from_pdf(pdf) 
        ocr_texts = parse_ocr_to_txt(pdf) 

        OUTPUT_FOLDER.mkdir(exist_ok=True)
        out_path = OUTPUT_FOLDER / f"{pdf.stem}.txt"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"{parsed_texts}\n{ocr_texts}")
        txt_files.append(out_path)

    return txt_files

if __name__ == "__main__":
    save_pdf_as_txt()