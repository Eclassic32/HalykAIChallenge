"""Единая точка входа к LLM для проекта: chat(prompt, files=...).

Backend — Google Gemini API.
"""
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

import ocr
import search

load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL_NAME = os.environ.get("GEMINI_MODEL_NAME", "gemini-3-flash-preview")

_client = None


def get_client():
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY не задан в .env")
        from google import genai
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


# ---------------------------------------------------------------------------
# Извлечение текста из файлов (pdf / csv / txt)
# ---------------------------------------------------------------------------

def extract_pdf_text(path: Path) -> str:
    """Сначала пробуем текстовый слой pymupdf, если пусто/мало — докидываем OCR."""
    text = search.extract_text_from_pdf(path)

    images = ocr.get_img_from_PDF(path)
    ocr_text = " ".join(ocr.OCR_image(img) for img in images)
    text = f"{text}\n{ocr_text}".strip()

    return text


def extract_csv_text(path: Path, max_rows: int = None) -> str:
    df = pd.read_csv(path)
    if max_rows:
        df = df.head(max_rows)
    return df.to_csv(index=False)


def extract_txt_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def extract_file_text(path) -> str:
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return extract_pdf_text(path)
    elif suffix == ".csv":
        return extract_csv_text(path)
    elif suffix == ".txt":
        return extract_txt_text(path)
    else:
        raise ValueError(f"Неподдерживаемый тип файла: {path}")


def _build_user_content(prompt: str, files) -> str:
    parts = []
    if files:
        for f in files:
            f = Path(f)
            parts.append(f"--- Файл: {f.name} ---\n{extract_file_text(f)}")
    parts.append(prompt)
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Публичная функция
# ---------------------------------------------------------------------------

def chat(prompt: str, files=None, system: str = None,
         temperature: float = 0, max_tokens: int = 2048) -> str:
    """Отправляет промпт (+ содержимое файлов) в Gemini и возвращает текст ответа.

    files — список путей к .pdf/.csv/.txt файлам, чьё содержимое будет
    вставлено в промпт перед вопросом пользователя.
    """
    from google.genai import types

    client = get_client()
    user_content = _build_user_content(prompt, files)

    config = types.GenerateContentConfig(
        temperature=temperature,
        max_output_tokens=max_tokens,
    )
    if system:
        config.system_instruction = system

    response = client.models.generate_content(
        model=GEMINI_MODEL_NAME,
        contents=user_content,
        config=config,
    )
    return response.text


if __name__ == "__main__":
    answer = chat("Reply with exactly: OK, связь работает.")
    print(answer)