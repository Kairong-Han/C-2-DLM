import os
import json
import re
import argparse

def extract_answer(text: str) -> str:

    if not text:
        return ""

    cleaned = re.sub(r"<\|.*?\|>", "", text)
    return cleaned.strip()

def evaluate_accuracy(folder_path: str):
    total = 0
    correct = 0

    for filename in os.listdir(folder_path):
        if not filename.endswith(".json"):
            continue
        filepath = os.path.join(folder_path, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        for item in data.get("generations", []):
            pred = extract_answer(item.get("generations", ""))
            gt = item.get("ground_truth", "").strip()

            if pred == gt:
                correct += 1
            total += 1

    accuracy = correct / total if total > 0 else 0.0
    print(f"total: {total}")
    print(f"correct: {correct}")
    print(f"acc: {accuracy:.2%}")

def main():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("--dir", type=str, help="")
    args = parser.parse_args()

    if not os.path.isdir(args.dir):
        print(f"{args.dir} ")
        return

    evaluate_accuracy(args.dir)

if __name__ == "__main__":
    main()
