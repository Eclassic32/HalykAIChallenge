"""Единая точка входа к LLM для проекта: chat(prompt, files=...).

Backend — Anthropic Claude API, модель Claude Sonnet 5 (claude-sonnet-5).
"""
import os
from pathlib import Path

import anthropic
import pandas as pd
from dotenv import load_dotenv

import ocr
import search

load_dotenv()

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
# Несколько ключей: ANTHROPIC_API_KEYS=key1,key2,key3 в .env (через запятую).
# Если задан только ANTHROPIC_API_KEY — используется он один.
_raw_keys = os.environ.get("ANTHROPIC_API_KEYS", "")
ANTHROPIC_API_KEYS = [k.strip() for k in _raw_keys.split(",") if k.strip()] or (
    [ANTHROPIC_API_KEY] if ANTHROPIC_API_KEY else []
)
ANTHROPIC_MODEL_NAME = os.environ.get("ANTHROPIC_MODEL_NAME", "claude-sonnet-5")

# effort управляет глубиной adaptive thinking Sonnet 5 (低→高: low / medium /
# high / xhigh / max). На Sonnet 5 ручной thinking.budget_tokens не
# поддерживается (400 error) и temperature/top_p/top_k игнорируются — единственный
# рычаг "думай сильнее/слабее" — именно effort. "High Effort" версия скрипта
# использует high по умолчанию (xhigh/max — ещё дороже и медленнее, но доступны
# через ANTHROPIC_EFFORT, если понадобится для особенно сложных заёмщиков).
ANTHROPIC_EFFORT = os.environ.get("ANTHROPIC_EFFORT", "high")

_clients = None
_current_key_index = 0


class AllKeysExhausted(RuntimeError):
    """Все доступные API-ключи упёрлись в лимит (429 rate_limit_error)."""


class TruncatedResponse(RuntimeError):
    """Ответ модели оборван по max_tokens (thinking + ответ не уместились)."""


def get_clients():
    global _clients
    if _clients is None:
        if not ANTHROPIC_API_KEYS:
            raise RuntimeError("Ни один ANTHROPIC_API_KEY / ANTHROPIC_API_KEYS не задан в .env")
        _clients = [anthropic.Anthropic(api_key=k) for k in ANTHROPIC_API_KEYS]
    return _clients


# ---------------------------------------------------------------------------
# Извлечение текста из файлов (pdf / csv / txt) — без изменений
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
         max_tokens: int = 2048, response_schema=None, effort: str = None) -> str:
    """Отправляет промпт (+ содержимое файлов) в Claude Sonnet 5 и возвращает текст ответа.

    files — список путей к .pdf/.csv/.txt файлам, чьё содержимое будет
    вставлено в промпт перед вопросом пользователя.

    response_schema — если задан (dict в формате JSON Schema), Claude
    гарантированно вернёт JSON строго этой структуры через Structured Outputs
    (output_config.format) — формат ответа невозможен в принципе, а не "по
    инструкции".

    effort — уровень reasoning-усилия ("low"/"medium"/"high"/"xhigh"/"max").
    Если не передан — берётся ANTHROPIC_EFFORT (по умолчанию "high").

    Если у текущего ключа кончился лимит (429 rate_limit_error), автоматически
    пробует следующий ключ из ANTHROPIC_API_KEYS. Если исчерпаны все —
    поднимает AllKeysExhausted. Транзиентные 5xx/529 (overloaded) уже
    ретраятся SDK автоматически (exponential backoff), отдельно их обрабатывать
    не нужно.
    """
    global _current_key_index

    clients = get_clients()
    user_content = _build_user_content(prompt, files)

    output_config = {"effort": effort or ANTHROPIC_EFFORT}
    if response_schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": response_schema}

    kwargs = dict(
        model=ANTHROPIC_MODEL_NAME,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": user_content}],
        output_config=output_config,
    )
    if system:
        kwargs["system"] = system

    n = len(clients)
    last_error = None
    for attempt in range(n):
        idx = (_current_key_index + attempt) % n
        try:
            # Стримим, а не .create(): SDK требует streaming для запросов,
            # которые потенциально могут идти дольше 10 минут (это зависит от
            # max_tokens и модели, а не от того, сколько реально займёт запрос).
            # get_final_message() ждёт полный ответ и возвращает тот же объект
            # Message, что и .create() — код ниже не меняется.
            with clients[idx].messages.stream(**kwargs) as stream:
                response = stream.get_final_message()
            _current_key_index = idx  # запоминаем рабочий ключ на будущее

            if response.stop_reason == "max_tokens":
                raise TruncatedResponse(
                    f"Ответ модели обрублен по лимиту max_tokens={max_tokens} "
                    f"(думание + ответ не уместились). Увеличьте max_tokens в вызове chat()."
                )

            return "".join(
                block.text for block in response.content if block.type == "text"
            )
        except anthropic.RateLimitError as e:
            # 429 rate_limit_error — у ключа кончился лимит, пробуем следующий
            last_error = e
            print(f"Ключ #{idx + 1}/{n} упёрся в rate_limit_error (429), пробую следующий...")

    raise AllKeysExhausted(
        f"Все {n} ключ(а/ей) упёрлись в лимит. Последняя ошибка: {last_error}"
    )


if __name__ == "__main__":
    answer = chat("Reply with exactly: OK, связь работает.")
    print(answer)