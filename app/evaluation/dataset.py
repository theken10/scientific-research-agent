import json
from pathlib import Path


def validate_row(row, line_number):
    """Reject incomplete gold annotations before they can produce misleading metrics."""
    prefix = f"Evaluation dataset line {line_number}"

    if not isinstance(row, dict):
        raise ValueError(f"{prefix}: each entry must be a JSON object")

    for field in ("id", "question"):
        value = row.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{prefix}: '{field}' must be a non-empty string")

    gold = row.get("gold")
    if not isinstance(gold, list) or not gold:
        raise ValueError(f"{prefix}: 'gold' must be a non-empty list")

    for index, item in enumerate(gold):
        item_prefix = f"{prefix}: gold[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{item_prefix} must be an object")

        doc = item.get("doc")
        if not isinstance(doc, str) or not doc.strip():
            raise ValueError(f"{item_prefix}.doc must be a non-empty string")

        pages = item.get("pages")
        if not isinstance(pages, list) or not pages:
            raise ValueError(
                f"{item_prefix}.pages must contain verified positive PDF page indexes"
            )
        if any(
            isinstance(page, bool) or not isinstance(page, int) or page < 1
            for page in pages
        ):
            raise ValueError(
                f"{item_prefix}.pages must contain only positive integer PDF page indexes"
            )


def load(path):
    rows = []
    for line_number, line in enumerate(Path(path).read_text().splitlines(), start=1):
        line = line.strip()
        if line and not line.startswith("#"):
            row = json.loads(line)
            validate_row(row, line_number)
            rows.append(row)
    if not rows:
        raise ValueError("Evaluation dataset contains no annotated questions")
    return rows
