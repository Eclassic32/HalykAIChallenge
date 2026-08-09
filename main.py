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

# Схема ответа собирается динамически под конкретного заёмщика (см.
# build_response_schema) — у разных заёмщиков разное число пунктов и разная
# нумерация (например, "5.1-5.3" вместо "6.1-6.3", или "6.1-6.4"), это видно
# из фактических ключей в submission_template.json, а не что-то, что можно
# захардкодить одним списком на всех.
_covenant_cell_schema = {
    "type": "OBJECT",
    "properties": {
        "status": {"type": "STRING", "enum": ["COMPLIANT", "BREACH"]},
        "actual": {"type": "NUMBER"},
        "evidence_txn_id": {"type": "STRING", "nullable": True},
    },
    "required": ["status", "actual", "evidence_txn_id"],
}


def build_response_schema(covenant_keys) -> dict:
    return {
        "type": "OBJECT",
        "properties": {key: _covenant_cell_schema for key in covenant_keys},
        "required": list(covenant_keys),
    }


SYSTEM_PROMPT = """Ты — финансовый аналитик банка. Тебе даны все документы, \
относящиеся к одному заёмщику (кредитный договор с финансовыми ковенантами, \
KYC-досье со списком связанных сторон, аудиторские записки), а также его \
транзакции из реестра. Документы «грязные»: среди них могут быть черновики, \
промежуточные версии и записки, явно помеченные как отменённые или \
заменённые окончательной версией — такие документы НЕ используй как источник \
истины, если в тексте сказано, что они предварительные/черновые/отменены, \
если только более авторитетный документ прямо не подтверждает их позицию.

Номер и количество пунктов финансовых ковенантов у разных заёмщиков могут \
отличаться (например, статья с ковенантами может называться "Статья 5" или \
"Статья 6", пунктов может быть 3 или 4) — ориентируйся на точный список \
пунктов, который тебе передан в запросе, а не на номера из других известных \
тебе договоров.

Для каждого запрошенного пункта определи:
- status: "COMPLIANT" если условие ковенанта соблюдено, "BREACH" если нарушено.
- actual: фактическое значение показателя, который ограничивает ковенант — \
ВСЕГДА положительное число (расходы по модулю), с точностью до 2 знаков после \
запятой. Суммы — в долларах, коэффициенты — обычным числом (1.68, не 1.68x).
- evidence_txn_id: ID ЕДИНСТВЕННОЙ транзакции, которая определяет вердикт \
(её переклассификация/включение/исключение меняет статус) — или null, если \
результат определяется агрегатом/коэффициентом, а не одной транзакцией.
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
    # договоры и KYC — вперёд, потом аудит, потом прочее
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


def process_scenario(scenario_id: str, account_id: str, covenant_keys, index: dict,
                      ledger: pd.DataFrame, key_index: int = None) -> dict:
    docs = docs_for_account(index, account_id)
    if not docs:
        print(f"  ВНИМАНИЕ: для {scenario_id} ({account_id}) не найдено ни одного документа!")

    keys_str = ", ".join(covenant_keys)
    schema = build_response_schema(covenant_keys)
    context = build_context(scenario_id, account_id, docs, ledger)

    for max_tokens in (16384, 32768):  # если первого бюджета не хватило — пробуем больше
        try:
            raw = ai.chat(
                prompt=context + f"\n\nЗаполни ответ по инструкции для пунктов: {keys_str}.",
                system=SYSTEM_PROMPT,
                temperature=0,
                max_tokens=max_tokens,
                response_schema=schema,
                key_index=key_index,
            )
            break
        except ai.TruncatedResponse as e:
            print(f"  {e} Повторяю с большим бюджетом...")
    else:
        print(f"  Не удалось получить полный ответ для {scenario_id} даже с увеличенным бюджетом.")
        return {}

    try:
        return parse_llm_json(raw)
    except json.JSONDecodeError as e:
        print(f"  Не удалось распарсить ответ модели для {scenario_id}: {e}")
        print(f"  Сырой ответ: {raw[:500]}")
        return {}


def save_submission(submission: dict):
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(submission, f, ensure_ascii=False, indent=2)


def cells_from_result(template: dict, scenario_id: str, result: dict) -> dict:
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
    return cells


def main():
    import concurrent.futures
    import threading

    with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
        template = json.load(f)

    ledger = pd.read_csv(LEDGER_PATH)
    account_to_scenario = build_account_to_scenario(ledger)
    scenario_to_account = {v: k for k, v in account_to_scenario.items()}

    index = load_index()

    # Если submission.json уже существует (например, от прерванного запуска),
    # продолжаем с того места, а не начинаем заново.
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

    def is_complete(scenario_id: str) -> bool:
        existing = submission["answers"].get(scenario_id)
        if not existing:
            return False
        needed_keys = template["answers"][scenario_id].keys()
        return all(
            key in existing and existing[key].get("status") is not None
            for key in needed_keys
        )

    pending = [sid for sid in scenario_ids if not is_complete(sid)]
    print(f"К обработке: {len(pending)} из {len(scenario_ids)} "
          f"(остальные уже полностью посчитаны).")

    n_keys = max(1, len(ai.GEMINI_API_KEYS))
    n_workers = min(n_keys, len(pending)) or 1
    print(f"Ключей: {n_keys}, потоков: {n_workers}.")

    lock = threading.Lock()
    stop_flag = threading.Event()  # выставляется, если все ключи разом исчерпаны

    def worker(task_index: int, scenario_id: str):
        if stop_flag.is_set():
            return scenario_id, None

        account_id = scenario_to_account.get(scenario_id)
        key_index = task_index % n_keys

        if not account_id:
            print(f"  ВНИМАНИЕ: нет account_id для {scenario_id} в леджере, пропуск.")
            return scenario_id, template["answers"][scenario_id]

        covenant_keys = list(template["answers"][scenario_id].keys())
        print(f"[ключ #{key_index + 1}] {scenario_id} -> {account_id}: старт")
        try:
            result = process_scenario(scenario_id, account_id, covenant_keys, index, ledger,
                                       key_index=key_index)
        except ai.AllKeysExhausted as e:
            print(f"  {scenario_id}: {e}")
            stop_flag.set()
            return scenario_id, None

        cells = cells_from_result(template, scenario_id, result)
        print(f"[ключ #{key_index + 1}] {scenario_id}: готово")
        return scenario_id, cells

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {
                executor.submit(worker, i, sid): sid
                for i, sid in enumerate(pending)
            }
            for future in concurrent.futures.as_completed(futures):
                scenario_id, cells = future.result()
                if cells is None:
                    continue
                with lock:
                    submission["answers"][scenario_id] = cells
                    save_submission(submission)
    except KeyboardInterrupt:
        print(f"\nПрервано пользователем. Прогресс сохранён в {OUTPUT_PATH} "
              f"({len(submission['answers'])}/{len(scenario_ids)} заёмщиков готово).")
        return

    done = len(submission["answers"])
    if stop_flag.is_set():
        print(f"\nОстановка: закончились токены на всех ключах. "
              f"Прогресс сохранён в {OUTPUT_PATH} ({done}/{len(scenario_ids)}). "
              f"Добавьте новый ключ в GEMINI_API_KEYS и запустите скрипт снова.")
    else:
        print(f"\nГотово -> {OUTPUT_PATH} ({done}/{len(scenario_ids)} заёмщиков)")


if __name__ == "__main__":
    main()