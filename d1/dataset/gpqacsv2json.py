import csv
import json
import random


def csv_to_jsonl(csv_file, jsonl_file, seed=42):
    random.seed(seed)
    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        with open(jsonl_file, 'w', encoding='utf-8') as out:
            for row in reader:
                question_text = row["Question"].strip()
                correct = row["Correct Answer"].strip()
                incorrects = [
                    row["Incorrect Answer 1"].strip(),
                    row["Incorrect Answer 2"].strip(),
                    row["Incorrect Answer 3"].strip(),
                ]
                options = [correct] + incorrects
                random.shuffle(options)
                labels = ["A", "B", "C", "D"]
                option_mapping = dict(zip(labels, options))
                correct_label = [k for k, v in option_mapping.items() if v == correct][0]
                q_str = "##Question: "+question_text + "\n\n##Choices\n" + "\n".join(
                    [f"{label}. {text}" for label, text in option_mapping.items()]
                )
                result = {
                    "problem": q_str,
                    "solution": correct_label,
                }
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
csv_to_jsonl("gpqa_main.csv", "gpqa_main.jsonl")
