import json

import pytest

from app.evaluation.dataset import load, validate_row


def valid_row():
    return {
        "id": "q1",
        "question": "How does the method work?",
        "gold": [{"doc": "paper.pdf", "pages": [1, 3]}],
    }


def test_valid_annotated_row_is_accepted():
    validate_row(valid_row(), 2)


@pytest.mark.parametrize(
    "pages",
    [[], None, "2", [0], [-1], [True], [1, False], [1.5]],
)
def test_invalid_page_annotations_are_rejected(pages):
    row = valid_row()
    row["gold"][0]["pages"] = pages
    with pytest.raises(ValueError, match="pages"):
        validate_row(row, 4)


@pytest.mark.parametrize(
    "field,value",
    [("id", ""), ("question", "  "), ("gold", []), ("gold", None)],
)
def test_required_fields_are_rejected_when_missing(field, value):
    row = valid_row()
    row[field] = value
    with pytest.raises(ValueError):
        validate_row(row, 3)


def test_invalid_gold_document_is_rejected():
    row = valid_row()
    row["gold"][0]["doc"] = ""
    with pytest.raises(ValueError, match="doc"):
        validate_row(row, 5)


def test_load_ignores_comments_and_validates_rows(tmp_path):
    dataset = tmp_path / "qa.jsonl"
    dataset.write_text(
        "# verified questions\n" + json.dumps(valid_row()) + "\n",
        encoding="utf-8",
    )
    assert load(dataset) == [valid_row()]


def test_load_rejects_unannotated_starter_entries(tmp_path):
    dataset = tmp_path / "qa.jsonl"
    dataset.write_text(json.dumps({
        "id": "q1",
        "question": "Question?",
        "gold": [{"doc": "paper.pdf", "pages": []}],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="pages"):
        load(dataset)


def test_load_rejects_empty_dataset(tmp_path):
    dataset = tmp_path / "empty.jsonl"
    dataset.write_text("# no questions yet\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no annotated questions"):
        load(dataset)
