"""Собирает submission.json.

Пайплайн:
  1. Читает индекс документов (parsed/documents_index.json — сделать
     `python index_documents.py`, если его ещё нет).
  2. Строит маппинг account_id -> scenario_id по леджеру (детерминированно).
  3. Для каждого scenario_id из submission_template.json собирает ВСЕ
     документы, где упоминается его account_id (договор, KYC, аудит — включая
     черновики, чтобы модель сама разобралась, какой документ авторитетный),
     плюс его строки из леджера.
  4. Просит Gemini заполнить все ковенанты этого заёмщика одним вызовом,
     в строгом JSON.
  5. Собирает всё в submission.json того же вида, что submission_template.json.

Запуск: python main.py
"""
import json
import re
from pathlib import Path

import pandas as pd

import ai

LEDGER_PATH = Path("master_ledger_2025.csv")
TEMPLATE_PATH = Path("submission_template.json")
INDEX_PATH = Path("parsed/documents_index.json")
OUTPUT_PATH = Path("submission.json")

TEAM_NAME = "Apophis"
CONTACT_EMAIL = "Amir.asanov04@gmail.com"
MODEL_NAME_FOR_SUBMISSION = "gemini-3-flash-preview"

SYSTEM_PROMPT = """Ты — финансовый аналитик банка. Тебе даны все документы, \
относящиеся к одному заёмщику (кредитный договор с финансовыми ковенантами, \
KYC-досье со списком связанных сторон, аудиторские записки), а также его \
транзакции из реестра. Документы «грязные»: среди них могут быть черновики, \
промежуточные версии и записки, явно помеченные как отменённые или \
заменённые окончательной версией — такие документы НЕ используй как источник \
истины, если в тексте сказано, что они предварительные/черновые/отменены, \
если только более авторитетный документ прямо не подтверждает их позицию.

Для каждого пункта (6.1, 6.2, 6.3) определи:
- status: "COMPLIANT" если условие ковенанта соблюдено, "BREACH" если нарушено.
- actual: фактическое значение показателя, который ограничивает ковенант — \
ВСЕГДА положительное число (расходы по модулю), с точностью до 2 знаков после \
запятой. Суммы — в долларах, коэффициенты — обычным числом (1.68, не 1.68x).
- evidence_txn_id: ID ЕДИНСТВЕННОЙ транзакции, которая определяет вердикт \
(её переклассификация/включение/исключение меняет статус) — или null, если \
результат определяется агрегатом/коэффициентом, а не одной транзакцией.

Отвечай СТРОГО в формате JSON, без markdown, без пояснений вне JSON:
{
  "6.1": {"status": "...", "actual": 0.0, "evidence_txn_id": null},
  "6.2": {"status": "...", "actual": 0.0, "evidence_txn_id": null},
  "6.3": {"status": "...", "actual": 0.0, "evidence_txn_id": null}
}
"""


def load_index() -> dict:
    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            f"{INDEX_PATH} не найден. Сначала запустите: python index_documents.py"
        )
    with open(INDEX_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_account_to_scenario(ledger: pd.DataFrame) -> dict:
    ledger = ledger.copy()
    ledger["scenario_id"] = ledger["txn_id"].str.extract(r"^TXN-([A-Za-z0-9]+)-")
    mapping = ledger.groupby("account_id")["scenario_id"].first().to_dict()
    return mapping


def docs_for_account(index: dict, account_id: str) -> list[dict]:
    docs = []
    for fname, meta in index.items():
        if account_id in meta.get("accounts", []):
            docs.append({"filename": fname, **meta})
    order = {"loan_agreement": 0, "kyc_dossier": 1, "audit_note": 2, "other": 3}
    docs.sort(key=lambda d: order.get(d["doc_type"], 9))
    return docs


def build_context(scenario_id: str, account_id: str, docs: list[dict], ledger: pd.DataFrame) -> str:
    parts = [f"Заёмщик: scenario_id={scenario_id}, account_id={account_id}\n"]

    for d in docs:
        flag = " [ПОМЕЧЕН КАК ЧЕРНОВИК/ПРОМЕЖУТОЧНЫЙ]" if d.get("possibly_draft") else ""
        parts.append(
            f"\n=== Документ: {d['filename']} (тип: {d['doc_type']}){flag} ===\n{d['text']}"
        )

    account_rows = ledger[ledger["account_id"] == account_id]
    parts.append(
        f"\n=== Транзакции по счёту {account_id} ({len(account_rows)} шт.) ===\n"
        + account_rows.to_csv(index=False)
    )

    return "\n".join(parts)


def parse_llm_json(raw: str) -> dict:
    """Модель иногда оборачивает JSON в ```json ... ``` — вырезаем."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    return json.loads(raw)


def process_scenario(scenario_id: str, account_id: str, index: dict, ledger: pd.DataFrame) -> dict:
    docs = docs_for_account(index, account_id)
    if not docs:
        print(f"  ВНИМАНИЕ: для {scenario_id} ({account_id}) не найдено ни одного документа!")

    context = build_context(scenario_id, account_id, docs, ledger)

    raw = ai.chat(
        prompt=context + "\n\nЗаполни JSON по инструкции для пунктов 6.1, 6.2, 6.3.",
        system=SYSTEM_PROMPT,
        temperature=0,
        max_tokens=4096,
    )

    try:
        return parse_llm_json(raw)
    except json.JSONDecodeError as e:
        print(f"  Не удалось распарсить ответ модели для {scenario_id}: {e}")
        print(f"  Сырой ответ: {raw[:500]}")
        return {}


def save_submission(submission: dict):
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(submission, f, ensure_ascii=False, indent=2)


def main():
    with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
        template = json.load(f)

    ledger = pd.read_csv(LEDGER_PATH)
    account_to_scenario = build_account_to_scenario(ledger)
    scenario_to_account = {v: k for k, v in account_to_scenario.items()}

    index = load_index()

    if OUTPUT_PATH.exists():
        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            submission = json.load(f)
        print(f"Найден существующий {OUTPUT_PATH}, продолжаю с того места.")
    else:
        submission = {
            "team": TEAM_NAME,
            "contact_email": CONTACT_EMAIL,
            "model": MODEL_NAME_FOR_SUBMISSION,
            "answers": {},
        }

    scenario_ids = list(template["answers"].keys())

    try:
        for i, scenario_id in enumerate(scenario_ids, 1):
            if scenario_id in submission["answers"]:
                print(f"[{i}/{len(scenario_ids)}] {scenario_id} — уже готово, пропуск")
                continue

            account_id = scenario_to_account.get(scenario_id)
            print(f"[{i}/{len(scenario_ids)}] {scenario_id} -> {account_id}")

            if not account_id:
                print(f"  ВНИМАНИЕ: нет account_id для {scenario_id} в леджере, пропуск.")
                submission["answers"][scenario_id] = template["answers"][scenario_id]
                save_submission(submission)
                continue

            result = process_scenario(scenario_id, account_id, index, ledger)

            cells = {}
            for covenant_key in template["answers"][scenario_id].keys():
                cell = result.get(covenant_key)
                if cell:
                    cells[covenant_key] = {
                        "status": cell.get("status"),
                        "actual": cell.get("actual"),
                        "evidence_txn_id": cell.get("evidence_txn_id"),
                    }
                else:
                    cells[covenant_key] = {"status": None, "actual": None, "evidence_txn_id": None}
            submission["answers"][scenario_id] = cells

            save_submission(submission)

    except ai.AllKeysExhausted as e:
        print(f"\nОстановка: {e}")
        print(f"Прогресс сохранён в {OUTPUT_PATH} "
              f"({len(submission['answers'])}/{len(scenario_ids)} заёмщиков готово). "
              f"Добавьте новый ключ в GEMINI_API_KEYS и запустите скрипт снова — "
              f"уже готовые заёмщики не будут пересчитываться.")
        return
    except KeyboardInterrupt:
        print(f"\nПрервано пользователем. Прогресс сохранён в {OUTPUT_PATH} "
              f"({len(submission['answers'])}/{len(scenario_ids)} заёмщиков готово).")
        return

    print(f"\nГотово -> {OUTPUT_PATH} (все {len(scenario_ids)} заёмщиков)")


if __name__ == "__main__":
    main()