import easyocr
import pymupdf

reader = easyocr.Reader(['ru', 'en'], gpu=True) 

def get_img_from_PDF(pdf_path):
    """Extract images from a PDF."""
    images = []
    try:
        with pymupdf.open(pdf_path) as doc:
            for page in doc:
                for img in page.get_images(full=True):
                    xref = img[0]
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    images.append(image_bytes)
    except Exception as e:
        print(f"Error extracting images from {pdf_path.name}: {e}")
        return []

    return images

def OCR_image(image_bytes):
    """Perform OCR on an image and return the extracted text."""
    if image_bytes:
        try:
            result = reader.readtext(image_bytes, detail=0)
            return " ".join(result)
        except Exception as e:
            print(f"Error performing OCR: {e}")
            return ""
        
    return ""