"""Индексирует все документы в documents/: извлекает текст, находит упомянутые
account_id (ACC-XXXX) и классифицирует тип документа. Результат кладёт в
parsed/documents_index.json, чтобы не парсить PDF заново на каждом шаге.

Запуск: python index_documents.py
"""
import json
import re
from pathlib import Path

import ai

DOCUMENTS_DIR = Path("documents")
OUTPUT_PATH = Path("parsed/documents_index.json")

ACCOUNT_RE = re.compile(r"(?:ACC|TELE)-\d{4,6}")

# Классификация по характерным маркерам в тексте документа.
# Порядок важен: более специфичные маркеры проверяются раньше.
TYPE_MARKERS = [
    ("loan_agreement", ["ДОГОВОР БАНКОВСКОГО ЗАЙМА", "Финансовые ковенанты"]),
    ("kyc_dossier", ["Досье «Знай своего клиент", "KYC"]),
    ("audit_note", ["аудит", "Аудит", "Chartered Accountants", "ведомост"]),
]


def classify_doc_type(text: str) -> str:
    for doc_type, markers in TYPE_MARKERS:
        if any(m in text for m in markers):
            return doc_type
    return "other"


def is_draft_or_superseded(text: str) -> bool:
    """Грубая эвристика-подсказка (не истина в последней инстанции — финальное
    решение всё равно принимает LLM на основании полного текста), чтобы
    пометить документы, которые явно называют себя черновиком/промежуточным."""
    markers = [
        "ПРОЕКТ", "черновик", "промежуточн", "НЕ ЯВЛЯЕТСЯ ОКОНЧАТЕЛЬНОЙ",
        "заменена окончательным", "предварительн",
    ]
    return any(m.lower() in text.lower() for m in markers)


def index_documents():
    pdf_files = sorted(DOCUMENTS_DIR.glob("*.pdf"))
    index = {}

    for i, pdf in enumerate(pdf_files, 1):
        print(f"\r[{i}/{len(pdf_files)}] {pdf.name}" + " " * 10, end="")
        try:
            text = ai.extract_pdf_text(pdf)
        except Exception as e:
            print(f"\nОшибка чтения {pdf.name}: {e}")
            continue

        accounts = sorted(set(ACCOUNT_RE.findall(text)))
        doc_type = classify_doc_type(text)

        index[pdf.name] = {
            "accounts": accounts,
            "doc_type": doc_type,
            "possibly_draft": is_draft_or_superseded(text),
            "char_count": len(text),
            "text": text,
        }

    print()
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)

    print(f"Готово: {len(index)} документов -> {OUTPUT_PATH}")

    # краткая сводка
    by_type = {}
    for v in index.values():
        by_type[v["doc_type"]] = by_type.get(v["doc_type"], 0) + 1
    print("По типам:", by_type)


if __name__ == "__main__":
    index_documents()