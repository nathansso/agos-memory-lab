import hashlib
import json
from pathlib import Path

import probe


ROOT = Path(__file__).parents[1]
FIXTURE = ROOT / "tests" / "fixture.json"
FIXTURE_SHA256 = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
RUN_ID = "a" * 64


def test_check_operand_partitions_answerable_contexts(tmp_path: Path) -> None:
  contexts = tmp_path / "contexts.jsonl"
  _jsonl(
    contexts,
    [
      _context("degree", "Business Administration appears here."),
      _context("update", "Only the old color blue appears here."),
      _context("missing_abs", "Dinner was good."),
    ],
  )
  args = _args(
    "check-operand",
    "--contexts",
    str(contexts),
    "--references",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--out",
    str(tmp_path / "operand.json"),
  )

  receipt = probe._check_operand(args)

  assert receipt["summary"] == {
    "cases": 3,
    "answerable": 2,
    "abstention": 1,
    "reader_testable": 1,
    "not_reader_testable": 1,
  }
  assert [case["reader_testability"] for case in receipt["cases"]] == [
    "reader-testable",
    "not-reader-testable",
    "not-applicable",
  ]


def test_check_support_requires_anchored_source_spans(tmp_path: Path) -> None:
  contexts = tmp_path / "contexts.jsonl"
  supports = tmp_path / "supports.json"
  _jsonl(
    contexts,
    [
      _context(
        "degree",
        "The degree was Business Administration.",
        selected_round_ids=["2:answer-1#round=0"],
      ),
      _context(
        "update",
        "An unrelated session mentioned green.",
        selected_occurrence_ids=["2:noise-2"],
      ),
      _context(
        "missing_abs",
        "Dinner was good.",
        selected_occurrence_ids=["0:noise-3"],
      ),
    ],
  )
  supports.write_text(
    json.dumps(
      {
        "schema": "agos-memory-lab-support-spans-v1",
        "revision": "fixture-support-v1",
        "dataset": _dataset(),
        "cases": [
          _support_case("degree", "2:answer-1", 0, "Business Administration"),
          _support_case("update", "1:new-color", 0, "green"),
        ],
      }
    )
  )
  args = _args(
    "check-support",
    "--contexts",
    str(contexts),
    "--supports",
    str(supports),
    "--references",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--out",
    str(tmp_path / "support.json"),
  )

  receipt = probe._check_support(args)

  assert receipt["summary"] == {
    "cases": 3,
    "answerable": 2,
    "abstention": 1,
    "requirements": 2,
    "matched_requirements": 1,
    "support_complete": 1,
    "support_incomplete": 1,
  }
  assert [case["support_complete"] for case in receipt["cases"]] == [True, False, None]


def test_check_support_rejects_spans_outside_answer_marked_turns(tmp_path: Path) -> None:
  supports = tmp_path / "supports.json"
  supports.write_text(
    json.dumps(
      {
        "schema": "agos-memory-lab-support-spans-v1",
        "revision": "fixture-support-v1",
        "dataset": _dataset(),
        "cases": [_support_case("degree", "2:answer-1", 1, "Congratulations")],
      }
    )
  )

  try:
    probe._supports(supports, corpus=probe.longmem._load(FIXTURE), dataset=_dataset())
  except probe.ProbeError as exc:
    assert str(exc) == "support_turn_not_annotated"
  else:
    raise AssertionError("unmarked support span accepted")


def test_answerability_reports_literal_bm25_score_signals(tmp_path: Path) -> None:
  retrieval = tmp_path / "retrieval.json"
  retrieval.write_text(
    json.dumps(
      {
        "schema": "agos-memory-lab-longmem-v1",
        "run_id": RUN_ID,
        "dataset": _dataset(),
        "config": {"retriever": "lexical", "candidates": 3, "top_k": 2},
        "cases": [
          {"question_id": "degree", "question_type": "single-session-user", "abstention": False},
          {"question_id": "update", "question_type": "knowledge-update", "abstention": False},
          {"question_id": "missing_abs", "question_type": "single-session-user", "abstention": True},
        ],
      }
    )
  )
  args = _args(
    "answerability",
    "--receipt",
    str(retrieval),
    "--references",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--out",
    str(tmp_path / "answerability.json"),
  )

  receipt = probe._answerability(args)

  assert receipt["summary"]["answerable"] == 2
  assert receipt["summary"]["abstention"] == 1
  assert receipt["summary"]["auroc"]["top1_score"] is not None
  assert all(case["top1_score"] is not None for case in receipt["cases"])


def test_code_failures_assigns_exactly_one_mechanical_label(tmp_path: Path) -> None:
  retrieval = tmp_path / "retrieval.json"
  contexts = tmp_path / "contexts.jsonl"
  hypotheses = tmp_path / "hypotheses.jsonl"
  evaluations = tmp_path / "evaluations.jsonl"
  retrieval.write_text(
    json.dumps(
      {
        "schema": "agos-memory-lab-longmem-v1",
        "run_id": RUN_ID,
        "dataset": _dataset(),
        "cases": [
          {"question_id": "degree", "retrieved_occurrence_ids": ["2:answer-1"]},
          {"question_id": "update", "retrieved_occurrence_ids": ["1:new-color"]},
          {"question_id": "missing_abs", "retrieved_occurrence_ids": ["0:noise-3"]},
        ],
      }
    )
  )
  _jsonl(
    contexts,
    [
      _context("degree", "The degree was Business Administration."),
      _context("update", "The old color was blue."),
      _context("missing_abs", "Dinner was good."),
    ],
  )
  _jsonl(
    hypotheses,
    [
      {"question_id": "degree", "hypothesis": "Business Administration and Law."},
      {"question_id": "update", "hypothesis": "Blue."},
      {"question_id": "missing_abs", "hypothesis": "In the closet."},
    ],
  )
  _jsonl(
    evaluations,
    [
      {"question_id": "degree", "official_label": False},
      {"question_id": "update", "official_label": False},
      {"question_id": "missing_abs", "official_label": False},
    ],
  )
  args = _args(
    "code-failures",
    "--receipt",
    str(retrieval),
    "--contexts",
    str(contexts),
    "--hypotheses",
    str(hypotheses),
    "--evaluations",
    str(evaluations),
    "--references",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--out",
    str(tmp_path / "failures.json"),
  )

  receipt = probe._code_failures(args)

  assert [case["label"] for case in receipt["cases"]] == [
    "reader-hedge",
    "lost-in-packing",
    "failed-abstention",
  ]
  assert sum(receipt["summary"]["labels"].values()) == receipt["summary"]["judged_wrong"] == 3


def _args(*values: str):
  return probe._parser().parse_args(values)


def _context(question_id: str, context: str, **extra: object) -> dict[str, object]:
  return {
    "run_id": RUN_ID,
    "question_id": question_id,
    "question": "Question?",
    "question_date": "2024/01/03 (Wed) 12:00",
    "context": context,
    "context_sha256": hashlib.sha256(context.encode()).hexdigest(),
    **extra,
  }


def _support_case(question_id: str, source_id: str, turn_index: int, text: str) -> dict[str, object]:
  case = next(value for value in json.loads(FIXTURE.read_text()) if value["question_id"] == question_id)
  session_index = int(source_id.split(":", 1)[0])
  content = case["haystack_sessions"][session_index][turn_index]["content"]
  start = content.index(text)
  return {
    "question_id": question_id,
    "requirements": [
      {
        "requirement_id": "evidence-1",
        "alternatives": [
          {
            "span_id": f"{question_id}-span-1",
            "source_occurrence_id": source_id,
            "location": {"kind": "turn", "turn_index": turn_index},
            "start": start,
            "end": start + len(text),
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
          }
        ],
      }
    ],
  }


def _dataset() -> dict[str, object]:
  return {
    "repository": "custom",
    "revision": "fixture-v1",
    "file": FIXTURE.name,
    "sha256": FIXTURE_SHA256,
    "size": FIXTURE.stat().st_size,
  }


def _jsonl(path: Path, values: list[dict[str, object]]) -> None:
  path.write_text("".join(f"{json.dumps(value)}\n" for value in values))
