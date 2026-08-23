import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

import longmem
import memory
from agos_memory.support import source_digest


ROOT = Path(__file__).parents[1]
FIXTURE = ROOT / "tests" / "fixture.json"
EXTRACTOR = ROOT / "tests" / "extractor.jsonl"


def test_compile_emits_exact_admission_and_replacement_lineage(tmp_path: Path) -> None:
  completed, receipt = _run(tmp_path)
  report = json.loads(completed.stdout)
  artifact = receipt["artifact"]
  artifact_body = {key: value for key, value in artifact.items() if key != "artifact_id"}
  receipt_body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}

  assert report["artifact_id"] == artifact["artifact_id"]
  assert report["sha256"] == _file_digest(tmp_path / "memory.json")
  assert artifact["artifact_id"] == memory._digest(artifact_body)
  assert receipt["receipt_sha256"] == memory._digest(receipt_body)
  assert artifact["summary"] == {
    "active_records": 3,
    "cases": 2,
    "outcomes": {"accept": 3, "reject": 1, "replace": 1},
    "proposals": 5,
  }

  degree, update = artifact["cases"]
  assert [decision["outcome"] for decision in degree["decisions"]] == ["accept", "reject"]
  assert degree["decisions"][0]["proposal"]["text"] == "The user bought a new bicycle."
  assert degree["decisions"][1]["reason"] == "duplicate"
  old, replacement, event = update["decisions"]
  assert replacement["outcome"] == "replace"
  assert replacement["replaced_record_ids"] == [old["record_id"]]
  assert old["record_id"] not in update["active_record_ids"]
  assert update["active_record_ids"] == sorted((replacement["record_id"], event["record_id"]))
  assert old["source"]["fragment"] == "0:old-color"

  for case in artifact["cases"]:
    for decision in case["decisions"]:
      source = decision["source"]
      source_body = {key: value for key, value in source.items() if key != "ref"}
      assert source["ref"] == f"source:{memory._digest(source_body)}"
      assert decision["proposal"]["source_refs"] == [source["ref"]]
      if decision["outcome"] != "reject":
        decision_body = {
          key: value
          for key, value in decision.items()
          if key not in {"proposal_id", "record_id"}
        }
        assert decision["record_id"] == "memory:" + memory._digest(
          {
            "schema": "agos-memory-lab-record-v1",
            "extractor": artifact["extractor"],
            "decision": decision_body,
          }
        )


def test_identical_inputs_are_byte_identical(tmp_path: Path) -> None:
  _, first = _run(tmp_path, name="first")
  _, second = _run(tmp_path, name="second")

  assert first == second
  assert (tmp_path / "first.json").read_bytes() == (tmp_path / "second.json").read_bytes()


def test_artifact_loader_rejects_a_rewritten_admission_summary(tmp_path: Path) -> None:
  _, receipt = _run(tmp_path)
  receipt["artifact"]["summary"]["proposals"] += 1
  artifact_body = {
    key: value
    for key, value in receipt["artifact"].items()
    if key != "artifact_id"
  }
  receipt["artifact"]["artifact_id"] = memory._digest(artifact_body)
  semantic = {
    key: value
    for key, value in receipt.items()
    if key not in {"run_id", "receipt_sha256"}
  }
  receipt["run_id"] = memory._digest(semantic)
  receipt_body = {
    key: value
    for key, value in receipt.items()
    if key != "receipt_sha256"
  }
  receipt["receipt_sha256"] = memory._digest(receipt_body)
  path = _write_json(tmp_path / "rewritten.json", receipt)

  with pytest.raises(memory.MemoryCompileError, match="^memory_artifact_summary_mismatch$"):
    memory.load(path, sha256=_file_digest(path))


def test_benchmark_labels_do_not_enter_the_memory_artifact(tmp_path: Path) -> None:
  source_case = memory._sources(longmem._load(FIXTURE))[0]
  assert not hasattr(source_case, "question")
  assert not hasattr(source_case, "question_type")
  assert not hasattr(source_case, "answer_session_ids")

  _, baseline = _run(tmp_path, name="baseline")
  values = json.loads(FIXTURE.read_text())
  for value in values:
    value["question"] = "Changed benchmark question"
    value["question_type"] = "changed-type"
    value["answer"] = "Changed gold answer"
    value["answer_session_ids"] = value["haystack_session_ids"][:1]
    for session in value["haystack_sessions"]:
      for turn in session:
        turn.pop("has_answer", None)
  dataset = _write_json(tmp_path / "labels.json", values)

  _, changed = _run(tmp_path, name="labels", dataset=dataset)

  assert changed["artifact"] == baseline["artifact"]
  assert changed["run_id"] != baseline["run_id"]


def test_extractor_proposal_and_source_changes_change_artifact_identity(tmp_path: Path) -> None:
  _, baseline = _run(tmp_path, name="baseline")
  values = _extractor_values()

  extractor_identity = deepcopy(values)
  extractor_identity[0]["config"]["model"] = "synthetic-v2"
  _, changed_extractor = _run(
    tmp_path,
    name="extractor",
    extractor=_write_jsonl(tmp_path / "extractor-identity.jsonl", extractor_identity),
  )

  proposal = deepcopy(values)
  proposal[-1]["text"] = "The user visited the library."
  _, changed_proposal = _run(
    tmp_path,
    name="proposal",
    extractor=_write_jsonl(tmp_path / "proposal.jsonl", proposal),
  )

  dataset_values = json.loads(FIXTURE.read_text())
  dataset_values[0]["haystack_sessions"][0][0]["content"] = "I bought a red bicycle."
  dataset = _write_json(tmp_path / "source.json", dataset_values)
  source = deepcopy(values)
  source[1]["source_digest"] = source_digest(
    "user: I bought a red bicycle.\nassistant: That sounds fun."
  )
  _, changed_source = _run(
    tmp_path,
    name="source",
    dataset=dataset,
    extractor=_write_jsonl(tmp_path / "source.jsonl", source),
  )

  artifact_id = baseline["artifact"]["artifact_id"]
  assert changed_extractor["artifact"]["artifact_id"] != artifact_id
  assert changed_proposal["artifact"]["artifact_id"] != artifact_id
  assert changed_source["artifact"]["artifact_id"] != artifact_id


def test_extractor_line_order_does_not_change_semantic_artifact(tmp_path: Path) -> None:
  _, baseline = _run(tmp_path, name="baseline")
  header, *rows = _extractor_values()
  extractor = _write_jsonl(tmp_path / "reordered.jsonl", [header, *reversed(rows)])

  _, reordered = _run(tmp_path, name="reordered", extractor=extractor)

  assert reordered["artifact"] == baseline["artifact"]
  assert reordered["run_id"] != baseline["run_id"]


def test_released_availability_admits_a_future_dated_haystack_source(tmp_path: Path) -> None:
  values = _extractor_values()
  values[0]["config"]["availability"] = "released"
  future = deepcopy(values[1])
  future.update(
    source_id="2:answer-1",
    session_date="2024/01/03 (Wed) 13:00",
    source_digest=source_digest(
      "user: I graduated with a degree in Business Administration.\n"
      "assistant: Congratulations."
    ),
    proposal_id="degree-1",
    text="The user earned a degree in Business Administration.",
  )
  extractor = _write_jsonl(tmp_path / "released.jsonl", [*values, future])

  _, receipt = _run(tmp_path, name="released", extractor=extractor)

  degree = receipt["artifact"]["cases"][0]
  assert degree["decisions"][-1]["source"]["fragment"] == "2:answer-1"
  artifact = memory.load(
    tmp_path / "released.json",
    sha256=_file_digest(tmp_path / "released.json"),
  )
  assert artifact.availability == "released"


def test_unknown_extractor_availability_fails_closed(tmp_path: Path) -> None:
  values = _extractor_values()
  values[0]["config"]["availability"] = "ambient"
  extractor = _write_jsonl(tmp_path / "ambient.jsonl", values)

  completed, _ = _run(tmp_path, name="ambient", extractor=extractor, check=False)

  assert completed.stderr.strip() == "extractor_availability_invalid"


@pytest.mark.parametrize(
  ("mutate", "error"),
  (
    (lambda rows: rows[1].update(case_id="unknown"), "extractor_case_missing"),
    (lambda rows: rows[1].update(source_id="99:missing"), "extractor_source_missing"),
    (lambda rows: rows[1].update(source_id="1:new-color"), "extractor_source_scope_mismatch"),
    (
      lambda rows: rows[1].update(
        source_id="2:answer-1",
        session_date="2024/01/03 (Wed) 13:00",
        source_digest="sha256:120e2d671900f6c06b579d17f5852a28147019fa8d5c3f3f5e718ab5f59c8723",
      ),
      "extractor_source_future",
    ),
    (
      lambda rows: rows[1].update(source_digest="sha256:" + "0" * 64),
      "extractor_source_digest_mismatch",
    ),
    (
      lambda rows: rows[1].update(session_date="2024/01/02 (Tue) 12:00"),
      "extractor_source_date_mismatch",
    ),
    (lambda rows: rows[2].update(proposal_id="bicycle-1"), "extractor_proposal_identity_duplicated"),
    (
      lambda rows: rows[2].update(
        source_id="0:noise-1",
        session_date="2024/01/01 (Mon) 12:00",
      ),
      "extractor_proposal_ordinal_duplicated",
    ),
  ),
)
def test_source_and_proposal_boundaries_fail_closed(
  tmp_path: Path,
  mutate: Any,
  error: str,
) -> None:
  values = _extractor_values()
  mutate(values)
  extractor = _write_jsonl(tmp_path / f"{error}.jsonl", values)

  completed, _ = _run(tmp_path, name=error, extractor=extractor, check=False)

  assert completed.returncode != 0
  assert completed.stderr.strip() == error


def test_cross_case_replacement_fails_closed(tmp_path: Path) -> None:
  values = _extractor_values()
  values[-1]["supersedes"] = ["bicycle-1"]
  extractor = _write_jsonl(tmp_path / "cross-case.jsonl", values)

  completed, _ = _run(tmp_path, name="cross-case", extractor=extractor, check=False)

  assert completed.returncode != 0
  assert completed.stderr.strip() == "extractor_supersedes_scope_mismatch"


def test_extractor_cannot_smuggle_benchmark_labels(tmp_path: Path) -> None:
  values = _extractor_values()
  values[1]["answer"] = "gold"
  extractor = _write_jsonl(tmp_path / "gold.jsonl", values)

  completed, _ = _run(tmp_path, name="gold", extractor=extractor, check=False)

  assert completed.returncode != 0
  assert completed.stderr.strip() == "extractor_row_invalid"


def test_v2_compiles_exact_ordered_evidence_spans_and_reloads(tmp_path: Path) -> None:
  values = _v2_values()
  values[1]["evidence"] = [
    {"turn_index": 0, "quote": "favorite color is blue"},
    {"turn_index": 1, "quote": "remember blue"},
  ]
  extractor = _write_jsonl(tmp_path / "source-backed.jsonl", values[:2])

  _, receipt = _run(tmp_path, name="source-backed", extractor=extractor)
  decision = receipt["artifact"]["cases"][0]["decisions"][0]
  spans = decision["evidence"]

  assert receipt["schema"] == "agos-memory-lab-memory-compile-v2"
  assert receipt["artifact"]["schema"] == "agos-memory-lab-memory-v2"
  assert spans == [
    {
      "turn_index": 0,
      "start": 3,
      "end": 25,
      "text_sha256": hashlib.sha256(b"favorite color is blue").hexdigest(),
      "role": "user",
    },
    {
      "turn_index": 1,
      "start": 7,
      "end": 20,
      "text_sha256": hashlib.sha256(b"remember blue").hexdigest(),
      "role": "assistant",
    },
  ]
  loaded = memory.load(
    tmp_path / "source-backed.json",
    sha256=_file_digest(tmp_path / "source-backed.json"),
  )
  assert loaded.schema == "agos-memory-lab-memory-v2"
  assert loaded.records[0].evidence_id == decision["evidence_id"]
  assert loaded.records[0].evidence == tuple(memory.EvidenceSpan(**span) for span in spans)


def test_v2_identical_inputs_are_byte_identical(tmp_path: Path) -> None:
  extractor = _write_jsonl(tmp_path / "source-backed.jsonl", _v2_values())

  _, first = _run(tmp_path, name="source-backed-first", extractor=extractor)
  _, second = _run(tmp_path, name="source-backed-second", extractor=extractor)

  assert first == second
  assert (tmp_path / "source-backed-first.json").read_bytes() == (
    tmp_path / "source-backed-second.json"
  ).read_bytes()


def test_v2_loader_fails_closed_on_an_invalid_evidence_span(tmp_path: Path) -> None:
  extractor = _write_jsonl(tmp_path / "source-backed.jsonl", _v2_values()[:2])
  _, receipt = _run(tmp_path, name="valid-source-backed", extractor=extractor)
  case = receipt["artifact"]["cases"][0]
  decision = case["decisions"][0]
  old_record_id = decision["record_id"]
  decision["evidence"][0]["end"] = decision["evidence"][0]["start"]
  decision["evidence_id"] = "evidence:" + memory._digest(
    {
      "schema": "agos-memory-lab-evidence-v1",
      "source_ref": decision["source"]["ref"],
      "spans": decision["evidence"],
    }
  )
  decision_body = {
    key: value
    for key, value in decision.items()
    if key not in {"proposal_id", "record_id"}
  }
  decision["record_id"] = "memory:" + memory._digest(
    {
      "schema": "agos-memory-lab-record-v2",
      "extractor": receipt["artifact"]["extractor"],
      "decision": decision_body,
    }
  )
  case["active_record_ids"] = [decision["record_id"]]
  case["historical_record_ids"] = [decision["record_id"]]
  assert decision["record_id"] != old_record_id
  _resign(receipt)
  path = _write_json(tmp_path / "invalid-span.json", receipt)

  with pytest.raises(memory.MemoryCompileError, match="^memory_artifact_evidence_invalid$"):
    memory.load(path, sha256=_file_digest(path))


@pytest.mark.parametrize(
  ("evidence", "reason"),
  (
    ([{"turn_index": 9, "quote": "blue"}], "evidence_turn_missing"),
    ([{"turn_index": 0, "quote": "favorite color was blue"}], "evidence_quote_missing"),
    ([{"turn_index": 0, "quote": "i"}], "evidence_quote_ambiguous"),
    (
      [
        {"turn_index": 0, "quote": "favorite color is blue"},
        {"turn_index": 0, "quote": "favorite color is blue"},
      ],
      "evidence_span_duplicated",
    ),
  ),
)
def test_v2_rejects_invalid_evidence_with_an_auditable_reason(
  tmp_path: Path,
  evidence: list[dict[str, Any]],
  reason: str,
) -> None:
  values = _v2_values()
  values[1]["evidence"] = evidence
  extractor = _write_jsonl(tmp_path / f"{reason}.jsonl", values[:2])

  _, receipt = _run(tmp_path, name=reason, extractor=extractor)
  artifact = receipt["artifact"]
  decision = artifact["cases"][0]["decisions"][0]

  assert decision["outcome"] == "reject"
  assert decision["reason"] == reason
  assert decision["evidence_validation"] == {"outcome": "reject", "reason": reason}
  assert artifact["summary"]["evidence_validation"] == {
    "outcomes": {"accept": 0, "reject": 1},
    "reasons": {reason: 1},
  }


def test_v2_state_keys_replace_only_the_current_exact_state(tmp_path: Path) -> None:
  values = _v2_values()
  extractor = _write_jsonl(tmp_path / "state.jsonl", values)

  _, receipt = _run(tmp_path, name="state", extractor=extractor)
  artifact = receipt["artifact"]
  case = artifact["cases"][0]
  old, additive, replacement, other_state, event, rejected_update = case["decisions"]

  assert old["outcome"] == "accept"
  assert replacement["outcome"] == "replace"
  assert replacement["replaced_record_ids"] == [old["record_id"]]
  assert rejected_update["outcome"] == "reject"
  assert rejected_update["proposal"]["supersedes"] == [replacement["record_id"]]
  assert replacement["record_id"] in case["active_record_ids"]
  assert old["record_id"] not in case["active_record_ids"]
  assert additive["record_id"] in case["active_record_ids"]
  assert other_state["record_id"] in case["active_record_ids"]
  assert event["record_id"] in case["active_record_ids"]
  assert set(case["historical_record_ids"]) == {
    old["record_id"],
    additive["record_id"],
    replacement["record_id"],
    other_state["record_id"],
    event["record_id"],
  }
  assert artifact["summary"] == {
    "cases": 1,
    "proposals": 6,
    "outcomes": {"accept": 4, "reject": 1, "replace": 1},
    "active_records": 4,
    "historical_records": 5,
    "evidence_validation": {
      "outcomes": {"accept": 5, "reject": 1},
      "reasons": {"evidence_quote_missing": 1},
    },
    "state_key_records": 4,
    "replacements": 1,
    "state_key_collisions": 2,
    "rejected_updates": 1,
  }


def _run(
  tmp_path: Path,
  *,
  name: str = "memory",
  dataset: Path = FIXTURE,
  extractor: Path = EXTRACTOR,
  check: bool = True,
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any]]:
  out = tmp_path / f"{name}.json"
  completed = subprocess.run(
    [
      sys.executable,
      "memory.py",
      "--file",
      str(dataset),
      "--sha256",
      _file_digest(dataset),
      "--revision",
      "fixture-v1",
      "--extractor",
      str(extractor),
      "--extractor-sha256",
      _file_digest(extractor),
      "--out",
      str(out),
    ],
    cwd=ROOT,
    check=check,
    capture_output=True,
    text=True,
  )
  return completed, json.loads(out.read_text()) if out.exists() else {}


def _extractor_values() -> list[dict[str, Any]]:
  return [json.loads(line) for line in EXTRACTOR.read_text().splitlines()]


def _v2_values() -> list[dict[str, Any]]:
  cases = {case.case_id: case for case in memory._sources(longmem._load(FIXTURE))}
  sessions = {session.source_id: session for session in cases["update"].sessions}
  header = {
    "type": "extractor",
    "schema": "agos-memory-lab-extractor-v2",
    "name": "agos-memory-lab",
    "revision": "longmem-source-backed-v1",
    "config": {"availability": "causal", "mode": "fixture-source-backed"},
  }

  def row(
    source_id: str,
    ordinal: int,
    proposal_id: str,
    text: str,
    kind: str,
    quote: str,
    state_key: str | None,
  ) -> dict[str, Any]:
    session = sessions[source_id]
    return {
      "type": "proposal",
      "case_id": "update",
      "source_id": source_id,
      "session_date": session.date,
      "source_digest": source_digest(session.content),
      "ordinal": ordinal,
      "proposal_id": proposal_id,
      "kind": kind,
      "text": text,
      "evidence": [{"turn_index": 0, "quote": quote}],
      "state_key": state_key,
    }

  return [
    header,
    row(
      "0:old-color",
      1,
      "old-color",
      "The user's favorite color is blue.",
      "preference",
      "My favorite color is blue.",
      "user.preference.favorite_color",
    ),
    row(
      "0:old-color",
      2,
      "additive",
      "The user discussed a favorite color.",
      "fact",
      "My favorite color is blue.",
      None,
    ),
    row(
      "1:new-color",
      1,
      "new-color",
      "The user's favorite color is green.",
      "preference",
      "My favorite color is now green.",
      "user.preference.favorite_color",
    ),
    row(
      "2:noise-2",
      1,
      "transport",
      "The user prefers walking for library trips.",
      "preference",
      "I walked to the library.",
      "user.preference.library_transport",
    ),
    row(
      "2:noise-2",
      2,
      "walk-event",
      "The user walked to the library.",
      "event",
      "I walked to the library.",
      None,
    ),
    row(
      "2:noise-2",
      3,
      "bad-update",
      "The user's favorite color is red.",
      "preference",
      "My favorite color is red.",
      "user.preference.favorite_color",
    ),
  ]


def _write_json(path: Path, value: Any) -> Path:
  path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
  return path


def _resign(receipt: dict[str, Any]) -> None:
  artifact = receipt["artifact"]
  artifact["artifact_id"] = memory._digest(
    {key: value for key, value in artifact.items() if key != "artifact_id"}
  )
  semantic = {
    key: value
    for key, value in receipt.items()
    if key not in {"run_id", "receipt_sha256"}
  }
  receipt["run_id"] = memory._digest(semantic)
  receipt["receipt_sha256"] = memory._digest(
    {key: value for key, value in receipt.items() if key != "receipt_sha256"}
  )


def _write_jsonl(path: Path, values: list[dict[str, Any]]) -> Path:
  path.write_text("".join(f"{json.dumps(value, sort_keys=True)}\n" for value in values))
  return path


def _file_digest(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()
