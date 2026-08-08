import json

import parsing_pdf
import search

submission = {}

def load_submission_json():
    file_name = "submission_template.json"
    with open(file_name, "r", encoding="utf-8") as f:
        return json.load(f)

def write_submission_json(data):
    file_name = "submission.json"
    with open(file_name, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

def fill_team_data():
    submission["team_name"] = "Apophis"
    submission["contact_email"] = "Amir.asanov04@gmail.com"
    submission["model"] = ""

def main():
    # txt_files = parsing_pdf.save_pdf_as_txt()
    submission = load_submission_json()
    # results = search.search_txt_files(txt_files, search.MAIN_PHRASES)
    print(submission)


if __name__ == "__main__":
    main()