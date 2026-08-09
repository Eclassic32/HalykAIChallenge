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
# Несколько ключей: GEMINI_API_KEYS=key1,key2,key3 в .env (через запятую).
# Если задан только GEMINI_API_KEY — используется он один.
_raw_keys = os.environ.get("GEMINI_API_KEYS", "")
GEMINI_API_KEYS = [k.strip() for k in _raw_keys.split(",") if k.strip()] or (
    [GEMINI_API_KEY] if GEMINI_API_KEY else []
)
GEMINI_MODEL_NAME = os.environ.get("GEMINI_MODEL_NAME", "gemini-3-flash-preview")

_clients = None
_current_key_index = 0
_clients_lock = __import__("threading").Lock()


class AllKeysExhausted(RuntimeError):
    """Все доступные API-ключи упёрлись в квоту (429)."""


class TruncatedResponse(RuntimeError):
    """Ответ модели оборван по max_output_tokens (thinking + ответ не уместились)."""


def get_clients():
    global _clients
    if _clients is None:
        with _clients_lock:
            if _clients is None:  # double-checked locking — на случай гонки потоков
                if not GEMINI_API_KEYS:
                    raise RuntimeError("Ни один GEMINI_API_KEY / GEMINI_API_KEYS не задан в .env")
                from google import genai
                _clients = [genai.Client(api_key=k) for k in GEMINI_API_KEYS]
    return _clients


# ---------------------------------------------------------------------------
# Извлечение текста из файлов (pdf / csv / txt)
# ---------------------------------------------------------------------------

def extract_pdf_text(path: Path) -> str:
    """Сначала пробуем текстовый слой pymupdf, если пусто/мало — докидываем OCR."""
    text = search.extract_text_from_pdf(path)

    if len(text.strip()) < 20:  # похоже на скан без текстового слоя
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
         temperature: float = 0, max_tokens: int = 2048, response_schema=None,
         key_index: int = None) -> str:
    """Отправляет промпт (+ содержимое файлов) в Gemini и возвращает текст ответа.

    files — список путей к .pdf/.csv/.txt файлам, чьё содержимое будет
    вставлено в промпт перед вопросом пользователя.

    response_schema — если задан (dict в формате Gemini Schema или Pydantic-
    модель), Gemini гарантированно вернёт JSON строго этой структуры.

    key_index — с какого ключа из GEMINI_API_KEYS начинать (для параллельных
    вызовов из разных потоков — каждый поток передаёт свой индекс, чтобы не
    толкаться на одном ключе). Если не задан — используется общий "последний
    рабочий" индекс (обычное последовательное использование).

    Если у ключа кончилась квота (429 RESOURCE_EXHAUSTED), автоматически
    пробует следующий по кругу. Если исчерпаны все — поднимает AllKeysExhausted.
    """
    global _current_key_index
    from google.genai import types
    from google.genai.errors import ClientError

    clients = get_clients()
    user_content = _build_user_content(prompt, files)

    config_kwargs = dict(
        temperature=temperature,
        max_output_tokens=max_tokens,
    )
    if system:
        config_kwargs["system_instruction"] = system
    if response_schema is not None:
        config_kwargs["response_mime_type"] = "application/json"
        config_kwargs["response_schema"] = response_schema

    config = types.GenerateContentConfig(**config_kwargs)

    n = len(clients)
    start = _current_key_index if key_index is None else (key_index % n)
    last_error = None
    for attempt in range(n):
        idx = (start + attempt) % n
        try:
            response = clients[idx].models.generate_content(
                model=GEMINI_MODEL_NAME,
                contents=user_content,
                config=config,
            )
            if key_index is None:
                _current_key_index = idx  # запоминаем рабочий ключ на будущее

            finish_reason = getattr(response.candidates[0], "finish_reason", None)
            if finish_reason is not None and str(finish_reason).upper().endswith("MAX_TOKENS"):
                raise TruncatedResponse(
                    f"Ответ модели обрублен по лимиту max_tokens={max_tokens} "
                    f"(думание + ответ не уместились). Увеличьте max_tokens в вызове chat()."
                )

            return response.text
        except ClientError as e:
            is_quota_error = getattr(e, "code", None) == 429 or "RESOURCE_EXHAUSTED" in str(e)
            if not is_quota_error:
                raise
            last_error = e
            print(f"Ключ #{idx + 1}/{n} исчерпал квоту, пробую следующий...")

    raise AllKeysExhausted(
        f"Все {n} ключ(а/ей) исчерпали квоту. Последняя ошибка: {last_error}"
    )


if __name__ == "__main__":
    answer = chat("Reply with exactly: OK, связь работает.")
    print(answer)