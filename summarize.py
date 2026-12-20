"""Summarize the archived measurements and optionally check the recovered text."""

import argparse
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RUNS = ("First_Execution", "Second_Execution", "Third_Execution", "Fourth_execution")
TABLES = {
    "embedded": "METRICS_ENCODED_IMAGES_FINAL_12.csv",
    "restored": "METRICS_DECODED_IMAGES_FINAL_12.csv",
    "text": "String_Comparison_final.csv",
}


def read_table(path):
    """Match the PNG and TXT records by their shared host_message stem."""
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = Path(row.pop("Image")).stem
            if key in records:
                raise ValueError(f"{path}: duplicate pair {key}")
            row.pop("time")  # Timings vary across runs.
            records[key] = row
    if not records:
        raise ValueError(f"{path}: no records")
    return records


def load_runs(root):
    """Count each pair once, after checking agreement across tables and runs."""
    reference = None
    for run in RUNS:
        tables = {
            name: read_table(root / "Metrics" / run / file)
            for name, file in TABLES.items()
        }
        for name, rows in tables.items():
            if rows.keys() != tables["text"].keys():
                raise ValueError(f"{run}: {name} and text have different pairs")
        if reference is None:
            reference = tables
        elif reference != tables:
            raise ValueError(f"{run}: non-timing measurements differ from {RUNS[0]}")
    return reference


def edit_distance(a, b):
    """Levenshtein distance with unit costs and one row of working memory."""
    if a == b:
        return 0
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        diagonal, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            above = row[j]
            row[j] = min(row[j - 1] + 1, above + 1, diagonal + (x != y))
            diagonal = above
    return row[-1]


def check_text(root, texts):
    """Cross-check the logged lengths and distances against nonempty files."""
    checked = identical = 0
    for key, row in texts.items():
        message = key.split("_", 1)[1]
        source = (root / "Input" / "Secret text" / f"{message}.txt").read_bytes()
        output = root / "Output" / "Text_Deciphered" / f"{key}.txt"
        decoded = output.read_bytes()
        if not decoded:
            print(f"Skipped empty output: {output.name}")
            continue
        a = "".join(source.decode("utf-8").split())
        b = "".join(decoded.decode("utf-8").split())
        expected = (int(row["original_count"]), int(row["Deciphered_count"]),
                    int(row["levenshtein_distance"]))
        if (len(a), len(b), edit_distance(a, b)) != expected:
            raise ValueError(f"{output.name}: counts or distance disagree with CSV")
        checked += 1
        identical += source == decoded
    print(f"Verified lengths and edit distances: {checked}/{len(texts)} pairs")
    print(f"Byte-identical files: {identical}/{checked} nonempty outputs")


def summarize(data):
    texts = data["text"]
    hosts, messages = zip(*(key.split("_", 1) for key in texts))
    print(f"{len(texts)} pairs, {len(set(hosts))} hosts, {len(set(messages))} messages")
    print(f"Non-timing measurements match across {len(RUNS)} runs.")
    for name in ("embedded", "restored"):
        rows = data[name].values()
        ssim = mean(float(r["SSIM"]) for r in rows)
        psnr = mean(float(r["PSNR"]) for r in rows)
        print(f"{name.capitalize()} host: mean SSIM {ssim:.4f}, mean PSNR {psnr:.2f} dB")
    edits = [int(row["levenshtein_distance"]) for row in texts.values()]
    length = sum(int(row["original_count"]) for row in texts.values())
    cosine = mean(float(r["Cosine_score"]) for r in texts.values())
    print(f"Mean cosine similarity: {cosine:.4f}")
    print(f"Mean edit distance: {mean(edits):.2f}")
    print(f"Character error rate: {sum(edits):,}/{length:,} = {sum(edits) / length:.2%}")
    print(f"Zero edit distance: {edits.count(0)}/{len(texts)} = {edits.count(0) / len(texts):.1%}")
    for short in (True, False):
        group = [r for r in texts.values() if (int(r["original_count"]) < 100) == short]
        if group:
            sizes = [int(r["original_count"]) for r in group]
            exact = sum(int(r["levenshtein_distance"]) == 0 for r in group)
            print(f"  {min(sizes)}-{max(sizes)} characters: {exact}/{len(group)} at zero edits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-text", action="store_true",
                        help="compare saved text files with the CSV records")
    args = parser.parse_args()
    try:
        results = load_runs(ROOT)
        summarize(results)
        if args.check_text:
            check_text(ROOT, results["text"])
    except (OSError, KeyError, ValueError, csv.Error) as error:
        parser.error(str(error))
