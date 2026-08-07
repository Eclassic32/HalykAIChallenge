import ocr
import sys
from pathlib import Path

PDF_FOLDER = r"./documents"

def save_ocr_values_to_txt():
    pdf_files = list(Path(PDF_FOLDER).glob("*.pdf"))

    for pdf in pdf_files:
        print("\r" + f"Scanning: {pdf.name}" + " " * 10)
        images = ocr.get_img_from_PDF(pdf)
        for image in images:
            ocr_text = ocr.OCR_image(image)
            print(ocr_text)

def main():
    save_ocr_values_to_txt()

if __name__ == "__main__":
    main()