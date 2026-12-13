"""Download and freeze the GSM8K data used in the thesis auxiliary experiment.

The script downloads the official GSM8K test split, stores the full test set
for provenance, and freezes the first 500 examples as the fixed evaluation
subset used by the final Zero-shot Step-by-Step protocol.
"""

from pathlib import Path
import json
from datasets import load_dataset


def write_jsonl(records, path):
    """Write iterable records to a UTF-8 JSONL file, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def extract_final_answer(answer_text):
    """Extract the canonical GSM8K final answer appearing after the #### delimiter."""
    if "####" in answer_text:
        return answer_text.split("####")[-1].strip()
    return ""


def main():
    """Download the GSM8K test split and freeze the first 500 examples used by the thesis protocol."""
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    raw_records = []

    for i, example in enumerate(dataset):
        raw_records.append(
            {
                "id": str(i),
                "source": "gsm8k",
                "split": "test",
                "question": example["question"],
                "answer": example["answer"],
                "final_answer": extract_final_answer(example["answer"]),
            }
        )

    gsm8k_500 = raw_records[:500]

    write_jsonl(raw_records, "data/raw/gsm8k_test.jsonl")
    write_jsonl(gsm8k_500, "data/gsm8k/gsm8k_500.jsonl")

    print(f"Saved full GSM8K test set: {len(raw_records)} examples")
    print(f"Saved frozen GSM8K subset: {len(gsm8k_500)} examples")
    print("Full file: data/raw/gsm8k_test.jsonl")
    print("500-sample file: data/gsm8k/gsm8k_500.jsonl")


if __name__ == "__main__":
    main()
