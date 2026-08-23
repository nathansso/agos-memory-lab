import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import case_manifest
import longmem
import memory


ROOT = Path(__file__).parents[1]
FIXTURE = ROOT / "tests" / "fixture.json"
EXTRACTOR = ROOT / "tests" / "extractor.jsonl"
FIXTURE_SHA256 = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()


def test_lexical_run_emits_a_verified_governed_receipt(tmp_path: Path) -> None:
  out = tmp_path / "receipt.json"
  contexts = tmp_path / "contexts.jsonl"
  completed = _run(
    "run",
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--retriever",
    "lexical",
    "--candidates",
    "3",
    "--top-k",
    "2",
    "--out",
    str(out),
    "--contexts",
    str(contexts),
  )

  report = json.loads(completed.stdout)
  receipt = json.loads(out.read_text())
  receipt_hash = receipt.pop("receipt_sha256")
  context = json.loads(contexts.read_text().splitlines()[0])

  assert receipt["run_id"] == report["run_id"]
  assert len(receipt["run_id"]) == 64
  assert receipt["dataset"]["sha256"] == FIXTURE_SHA256
  assert receipt["summary"]["cases"] == 3
  assert receipt["summary"]["eligible"] == 2
  assert receipt["summary"]["ignored_abstention"] == 1
  assert receipt["summary"]["selection"]["mean_selected_items"] == 1.66666667
  assert receipt["summary"]["selection"]["mean_distinct_sessions"] == 1.66666667
  assert receipt["cases"][0]["retrieved_session_ids"][0] == "answer-1"
  assert receipt["cases"][0]["retrieved_occurrence_ids"] == ["2:answer-1", "1:noise-1"]
  assert receipt["cases"][0]["depth_omissions"] == [
    {"source_id": "0:noise-1", "rank": 3, "reason": "retrieval_depth"}
  ]
  assert receipt["cases"][0]["selected_session_ids"][0] == "answer-1"
  assert context["question_id"] == "degree"
  assert context["run_id"] == receipt["run_id"]
  assert receipt["contexts"] == {
    "file": "contexts.jsonl",
    "sha256": hashlib.sha256(contexts.read_bytes()).hexdigest(),
  }
  assert "assistant: Congratulations." in context["context"]
  assert "answer" not in context
  assert receipt_hash == hashlib.sha256(
    json.dumps(receipt, separators=(",", ":"), sort_keys=True).encode()
  ).hexdigest()


def test_ranking_artifact_is_gold_free_routed_and_deterministic(tmp_path: Path) -> None:
  rankings = []
  for index in range(2):
    out = tmp_path / f"ranking-{index}.json"
    _command(
      "rank",
      "--file",
      str(FIXTURE),
      "--sha256",
      FIXTURE_SHA256,
      "--revision",
      "fixture-v1",
      "--retriever",
      "lexical",
      "--candidates",
      "3",
      "--out",
      str(out),
    )
    value = json.loads(out.read_text())
    semantic = {
      key: value[key]
      for key in ("schema", "benchmark", "dataset", "config", "cases")
    }
    assert value["ranking_id"] == longmem._digest(semantic)
    assert value["cases"][0]["candidates"][0]["route"] == {
      "lane": "lexical",
      "rank": 1,
      "signal": "lexical",
    }
    assert not {"question", "answer_session_ids", "context"} & _keys(value)
    value.pop("measurements")
    value.pop("receipt_sha256")
    rankings.append(value)

  assert rankings[0] == rankings[1]


def test_replay_matches_the_pre_split_lexical_operating_point(tmp_path: Path) -> None:
  out = tmp_path / "selection.json"

  _run(
    "run",
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--retriever",
    "lexical",
    "--candidates",
    "3",
    "--top-k",
    "2",
    "--out",
    str(out),
  )

  cases = {
    case["question_id"]: (
      case["selected_occurrence_ids"],
      case["kernel"]["content_sha256"],
    )
    for case in json.loads(out.read_text())["cases"]
  }
  assert cases == {
    "degree": (
      ["2:answer-1", "1:noise-1"],
      "afae152793b255fab0267fc840893bda600214a45e922ac5929e5d778519683a",
    ),
    "update": (
      ["0:old-color", "1:new-color"],
      "9a9a9401d82f45809c4dc6db1a61f0ee21cad3a0a3191a89ca93d0feecfdb34f",
    ),
    "missing_abs": (
      ["0:noise-3"],
      "35d1b1af2c3c41c61bfbffa7579e0ce6fb0ec6feccec57f8298c4f563f8f23ba",
    ),
  }


def test_selection_fails_closed_on_ranking_hash_dataset_manifest_and_retriever_drift(
  tmp_path: Path,
) -> None:
  ranking = tmp_path / "ranking.json"
  common = (
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
  )
  _command("rank", *common, "--out", str(ranking))
  ranking_sha256 = hashlib.sha256(ranking.read_bytes()).hexdigest()

  wrong_hash = _command(
    "select",
    *common,
    "--ranking",
    str(ranking),
    "--ranking-sha256",
    "0" * 64,
    "--depth",
    "2",
    "--out",
    str(tmp_path / "wrong-hash.json"),
    check=False,
  )
  wrong_dataset = _command(
    "select",
    *common[:-1],
    "fixture-v2",
    "--ranking",
    str(ranking),
    "--ranking-sha256",
    ranking_sha256,
    "--depth",
    "2",
    "--out",
    str(tmp_path / "wrong-dataset.json"),
    check=False,
  )
  manifest = tmp_path / "manifest.json"
  source = {
    "repository": "custom",
    "revision": "fixture-v1",
    "path": FIXTURE,
    "sha256": FIXTURE_SHA256,
    "size": FIXTURE.stat().st_size,
  }
  manifest.write_text(
    json.dumps(
      case_manifest.build(
        longmem._load(FIXTURE),
        benchmark={
          "repository": longmem._BENCHMARK_REPOSITORY,
          "revision": longmem._BENCHMARK_REVISION,
        },
        dataset=source,
        revision="fixture-sample-v1",
        seed="fixture-seed-v1",
        cases_per_type=1,
        abstention_per_type=0,
      ),
      sort_keys=True,
    )
    + "\n"
  )
  wrong_manifest = _command(
    "select",
    *common,
    "--manifest",
    str(manifest),
    "--ranking",
    str(ranking),
    "--ranking-sha256",
    ranking_sha256,
    "--depth",
    "2",
    "--out",
    str(tmp_path / "wrong-manifest.json"),
    check=False,
  )
  drifted = json.loads(ranking.read_text())
  drifted["config"]["retriever_identity"]["text"] = "assistant turns"
  _resign_ranking(drifted)
  ranking.write_text(json.dumps(drifted, indent=2, sort_keys=True) + "\n")
  wrong_retriever = _command(
    "select",
    *common,
    "--ranking",
    str(ranking),
    "--ranking-sha256",
    hashlib.sha256(ranking.read_bytes()).hexdigest(),
    "--depth",
    "2",
    "--out",
    str(tmp_path / "wrong-retriever.json"),
    check=False,
  )

  assert wrong_hash.stderr.strip() == "ranking_sha256_mismatch"
  assert wrong_dataset.stderr.strip() == "ranking_dataset_mismatch"
  assert wrong_manifest.stderr.strip() == "ranking_scope_mismatch"
  assert wrong_retriever.stderr.strip() == "ranking_retriever_identity_mismatch"


def test_memory_run_reopens_source_linked_records_before_context(tmp_path: Path) -> None:
  artifact, artifact_sha256 = _artifact(tmp_path)
  out = tmp_path / "memory-receipt.json"
  contexts = tmp_path / "memory-contexts.jsonl"

  _run(
    "run",
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--source",
    "memories",
    "--artifact",
    str(artifact),
    "--artifact-sha256",
    artifact_sha256,
    "--retriever",
    "lexical",
    "--candidates",
    "3",
    "--top-k",
    "2",
    "--out",
    str(out),
    "--contexts",
    str(contexts),
  )

  receipt = json.loads(out.read_text())
  context = json.loads(contexts.read_text().splitlines()[1])
  update = receipt["cases"][1]

  assert receipt["config"]["source"] == "memories"
  assert "episodes" not in receipt["config"]
  assert receipt["contexts"] == {
    "file": "memory-contexts.jsonl",
    "sha256": hashlib.sha256(contexts.read_bytes()).hexdigest(),
  }
  assert receipt["config"]["artifact"]["sha256"] == artifact_sha256
  assert receipt["config"]["artifact"]["extractor"]["sha256"] == hashlib.sha256(
    EXTRACTOR.read_bytes()
  ).hexdigest()
  assert receipt["config"]["artifact"]["admission"] == {
    "cases": 2,
    "proposals": 5,
    "outcomes": {"accept": 3, "reject": 1, "replace": 1},
    "reasons": {"duplicate": 1},
  }
  assert "selected_occurrence_ids" not in update
  assert "selected_episode_occurrence_ids" not in update
  assert update["selected_session_ids"] == ["noise-2", "new-color"]
  assert update["selected_source_occurrence_ids"] == ["2:noise-2", "1:new-color"]
  assert [item["decision"] for item in update["kernel"]["retention"]] == ["retain", "retain"]
  assert [item["decision"] for item in update["kernel"]["support"]] == ["current", "current"]
  assert [item["record_id"] for item in update["kernel"]["support"]] == update["selected_memory_ids"]
  assert "The user's favorite color is green." in context["context"]
  assert "blue" not in context["context"]
  assert "assistant:" not in context["context"]
  assert "answer" not in context


def test_memory_run_adds_one_bounded_current_episode(tmp_path: Path) -> None:
  artifact, artifact_sha256 = _artifact(tmp_path)
  out = tmp_path / "mixed-receipt.json"
  contexts = tmp_path / "mixed-contexts.jsonl"

  _run(
    "run",
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--source",
    "memories",
    "--artifact",
    str(artifact),
    "--artifact-sha256",
    artifact_sha256,
    "--retriever",
    "lexical",
    "--candidates",
    "3",
    "--top-k",
    "2",
    "--episodes",
    "1",
    "--out",
    str(out),
    "--contexts",
    str(contexts),
  )

  receipt = json.loads(out.read_text())
  context = {
    value["question_id"]: value
    for value in map(json.loads, contexts.read_text().splitlines())
  }
  degree, update = receipt["cases"][:2]

  assert receipt["config"]["episodes"] == 1
  assert degree["episode_omissions"] == [
    {"source_occurrence_id": "2:answer-1", "reason": "after_cutoff"},
  ]
  assert "2:answer-1" not in degree["retrieved_episode_occurrence_ids"]
  assert len(degree["selected_episode_occurrence_ids"]) <= 1
  assert len(update["selected_memory_ids"]) + len(update["selected_episode_occurrence_ids"]) <= 2
  assert set(update["selected_memory_ids"]) <= {
    item["record_id"] for item in update["kernel"]["support"] if item["decision"] == "current"
  }
  assert set(update["selected_episode_occurrence_ids"]) <= {
    session.source_id for session in longmem._load(FIXTURE)[1].sessions
  }
  assert "Session Date:" in context["update"]["context"]
  assert context["update"]["context_sha256"] == update["kernel"]["content_sha256"]


def test_released_memory_run_can_select_a_future_dated_haystack_episode(tmp_path: Path) -> None:
  rows = [json.loads(line) for line in EXTRACTOR.read_text().splitlines()]
  rows[0]["config"]["availability"] = "released"
  future = {**rows[1]}
  future.update(
    source_id="2:answer-1",
    session_date="2024/01/03 (Wed) 13:00",
    source_digest=memory.source_digest(
      "user: I graduated with a degree in Business Administration.\n"
      "assistant: Congratulations."
    ),
    proposal_id="degree-1",
    text="The user earned a degree in Business Administration.",
  )
  extractor = tmp_path / "released.jsonl"
  extractor.write_text(
    "".join(f"{json.dumps(row, sort_keys=True)}\n" for row in [*rows, future])
  )
  artifact, artifact_sha256 = _artifact(tmp_path, extractor=extractor)
  out = tmp_path / "released-receipt.json"

  _run(
    "run",
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--source",
    "memories",
    "--artifact",
    str(artifact),
    "--artifact-sha256",
    artifact_sha256,
    "--retriever",
    "oracle",
    "--candidates",
    "3",
    "--top-k",
    "2",
    "--episodes",
    "1",
    "--out",
    str(out),
  )

  receipt = json.loads(out.read_text())
  degree = receipt["cases"][0]
  assert receipt["config"]["artifact"]["extractor"]["config"]["availability"] == "released"
  assert degree["retrieved_episode_occurrence_ids"] == ["2:answer-1"]
  assert degree["episode_omissions"] == []


def test_memory_run_omits_an_expired_record_before_context(tmp_path: Path) -> None:
  rows = [json.loads(line) for line in EXTRACTOR.read_text().splitlines()]
  rows[4]["expires_days"] = 1
  extractor = tmp_path / "expiring.jsonl"
  extractor.write_text("".join(f"{json.dumps(row, sort_keys=True)}\n" for row in rows))
  artifact, artifact_sha256 = _artifact(tmp_path, extractor=extractor)
  out = tmp_path / "expired.json"
  contexts = tmp_path / "expired-contexts.jsonl"

  _run(
    "run",
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--source",
    "memories",
    "--artifact",
    str(artifact),
    "--artifact-sha256",
    artifact_sha256,
    "--retriever",
    "lexical",
    "--candidates",
    "3",
    "--top-k",
    "2",
    "--out",
    str(out),
    "--contexts",
    str(contexts),
  )

  update = json.loads(out.read_text())["cases"][1]
  context = json.loads(contexts.read_text().splitlines()[1])["context"]

  assert update["selected_session_ids"] == ["noise-2"]
  assert {item.get("reason") for item in update["kernel"]["retention"]} == {None, "expired"}
  assert "favorite color" not in context


def test_memory_source_requires_an_exact_matching_artifact(tmp_path: Path) -> None:
  artifact, artifact_sha256 = _artifact(tmp_path)
  base = (
    "run",
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--source",
    "memories",
    "--out",
    str(tmp_path / "no.json"),
  )

  missing = _run(*base, check=False)
  wrong_digest = _run(
    *base,
    "--artifact",
    str(artifact),
    "--artifact-sha256",
    "0" * 64,
    check=False,
  )
  wrong_revision = _run(
    "run",
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v2",
    "--source",
    "memories",
    "--artifact",
    str(artifact),
    "--artifact-sha256",
    artifact_sha256,
    "--out",
    str(tmp_path / "no.json"),
    check=False,
  )

  assert missing.stderr.strip() == "memory_artifact_identity_required"
  assert wrong_digest.stderr.strip() == "memory_artifact_sha256_mismatch"
  assert wrong_revision.stderr.strip() == "memory_artifact_dataset_mismatch"


def test_selection_rejects_a_different_valid_memory_artifact(tmp_path: Path) -> None:
  first = tmp_path / "first"
  second = tmp_path / "second"
  second.mkdir()
  artifact, artifact_sha256 = _artifact(first)
  rows = [json.loads(line) for line in EXTRACTOR.read_text().splitlines()]
  rows[0]["revision"] = "2"
  extractor = second / "extractor.jsonl"
  extractor.write_text("".join(f"{json.dumps(row, sort_keys=True)}\n" for row in rows))
  other, other_sha256 = _artifact(second, extractor=extractor)
  ranking = tmp_path / "ranking.json"
  source = (
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--source",
    "memories",
  )
  _command(
    "rank",
    *source,
    "--artifact",
    str(artifact),
    "--artifact-sha256",
    artifact_sha256,
    "--out",
    str(ranking),
  )

  completed = _command(
    "select",
    *source,
    "--artifact",
    str(other),
    "--artifact-sha256",
    other_sha256,
    "--ranking",
    str(ranking),
    "--ranking-sha256",
    hashlib.sha256(ranking.read_bytes()).hexdigest(),
    "--depth",
    "2",
    "--out",
    str(tmp_path / "selection.json"),
    check=False,
  )

  assert completed.stderr.strip() == "ranking_scope_mismatch"


def test_memory_support_omits_source_drift_and_records_the_failure(tmp_path: Path) -> None:
  artifact_path, artifact_sha256 = _artifact(tmp_path)
  cases = longmem._load(FIXTURE)
  source = {
    "repository": "custom",
    "revision": "fixture-v1",
    "sha256": FIXTURE_SHA256,
    "size": FIXTURE.stat().st_size,
  }
  args = SimpleNamespace(
    source="memories",
    artifact=artifact_path,
    artifact_sha256=artifact_sha256,
  )
  changed = replace(
    cases[1],
    sessions=tuple(
      replace(session, content="changed")
      if session.source_id == "1:new-color"
      else session
      for session in cases[1].sessions
    ),
  )
  artifact, grouped = longmem._load_memories(
    args,
    source=source,
    cases=(cases[0], changed, cases[2]),
  )
  stale = next(
    value
    for value in grouped["update"]
    if value.session.source_id == "1:new-color"
  )

  result = longmem._govern_memory(
    changed,
    grouped["update"],
    (longmem.Hit(stale.record.record_id),),
    artifact=artifact,
    source=source,
    retriever="lexical",
    top_k=1,
    chars=100,
    lexical_weight=0,
  )

  assert result["selected_memory_ids"] == ()
  assert result["content"] == ""
  assert result["receipt"]["support"] == (
    {
      "record_id": stale.record.record_id,
      "source_ref": stale.record.source_ref,
      "source_occurrence_id": "1:new-color",
      "source_digest": stale.record.source.digest,
      "reopened_digest": longmem.source_digest("changed"),
      "decision": "stale",
    },
  )
  assert result["receipt"]["outcomes"] == ()


def test_memory_governance_rejects_a_record_from_another_case(tmp_path: Path) -> None:
  artifact_path, artifact_sha256 = _artifact(tmp_path)
  artifact = memory.load(artifact_path, sha256=artifact_sha256)
  cases = longmem._load(FIXTURE)
  source = {
    "repository": "custom",
    "revision": "fixture-v1",
    "sha256": FIXTURE_SHA256,
    "size": FIXTURE.stat().st_size,
  }
  args = SimpleNamespace(
    source="memories",
    artifact=artifact_path,
    artifact_sha256=artifact_sha256,
  )
  _, grouped = longmem._load_memories(args, source=source, cases=cases)
  foreign = grouped["update"][0]

  with pytest.raises(longmem.LongMemError, match="^memory_record_scope_mismatch$"):
    longmem._govern_memory(
      cases[0],
      (foreign,),
      (longmem.Hit(foreign.record.record_id),),
      artifact=artifact,
      source=source,
      retriever="lexical",
      top_k=1,
      chars=100,
      lexical_weight=0,
    )


def test_source_backed_memory_ranks_compact_text_but_renders_exact_evidence(
  tmp_path: Path,
) -> None:
  artifact_path, artifact_sha256 = _source_backed_artifact(tmp_path)
  out = tmp_path / "source-backed-receipt.json"
  contexts = tmp_path / "source-backed-contexts.jsonl"

  _run(
    "run",
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--source",
    "memories",
    "--artifact",
    str(artifact_path),
    "--artifact-sha256",
    artifact_sha256,
    "--retriever",
    "lexical",
    "--candidates",
    "2",
    "--top-k",
    "2",
    "--out",
    str(out),
    "--contexts",
    str(contexts),
  )

  receipt = json.loads(out.read_text())
  update = receipt["cases"][1]
  context = json.loads(contexts.read_text().splitlines()[1])["context"]
  artifact = memory.load(artifact_path, sha256=artifact_sha256)
  records = tuple(record for record in artifact.records if record.case_id == "update")
  sessions = {session.source_id: session for session in longmem._load(FIXTURE)[1].sessions}
  entries = longmem._memory_entries(
    tuple(
      longmem.Memory(record=record, session=sessions[record.source.fragment])
      for record in records
    )
  )

  assert {entry.text for entry in entries} == {record.text for record in records}
  assert len(update["retrieved_memory_ids"]) == 2
  assert len(update["selected_memory_ids"]) == 1
  assert context.count("My favorite color is now green.") == 1
  assert "Source date: 2024/02/02 (Fri) 12:00" in context
  assert "Source evidence:\nUser: My favorite color is now green." in context
  assert update["kernel"]["ranked_record_count"] == 2
  assert update["kernel"]["distinct_evidence_value_count"] == 1
  assert update["kernel"]["duplicate_records_collapsed"] == 1
  assert update["kernel"]["distinct_source_sessions_selected"] == 1
  evidence_value = update["kernel"]["evidence_values"][0]
  assert evidence_value["selected"] is True
  assert set(evidence_value["contributing_memory_ids"]) == set(update["retrieved_memory_ids"])
  assert [route["rank"] for route in evidence_value["retrieval_routes"]] == [1, 2]


def test_source_backed_reader_omits_invalid_reopened_evidence(tmp_path: Path) -> None:
  artifact_path, artifact_sha256 = _source_backed_artifact(tmp_path)
  artifact = memory.load(artifact_path, sha256=artifact_sha256)
  case = longmem._load(FIXTURE)[1]
  source = {
    "repository": "custom",
    "revision": "fixture-v1",
    "sha256": FIXTURE_SHA256,
    "size": FIXTURE.stat().st_size,
  }
  args = SimpleNamespace(
    source="memories",
    artifact=artifact_path,
    artifact_sha256=artifact_sha256,
  )
  _, grouped = longmem._load_memories(args, source=source, cases=longmem._load(FIXTURE))
  changed = replace(
    case,
    sessions=tuple(
      replace(session, turns=(longmem.Turn(role="user", content="changed"), *session.turns[1:]))
      if session.source_id == "1:new-color"
      else session
      for session in case.sessions
    ),
  )
  values = tuple(
    replace(value, session=next(session for session in changed.sessions if session.source_id == value.session.source_id))
    for value in grouped["update"]
  )
  hits = tuple(longmem.Hit(value.record.record_id) for value in values)

  result = longmem._govern_memory(
    changed,
    values,
    hits,
    artifact=artifact,
    source=source,
    retriever="lexical",
    top_k=2,
    chars=1_000,
    lexical_weight=0,
  )

  assert result["selected_memory_ids"] == ()
  assert result["content"] == ""
  assert {item["decision"] for item in result["receipt"]["support"]} == {"invalid"}
  assert {item["reason"] for item in result["receipt"]["support"]} == {
    "memory_evidence_span_invalid"
  }


def test_source_backed_reader_never_emits_partial_evidence(tmp_path: Path) -> None:
  artifact_path, artifact_sha256 = _source_backed_artifact(tmp_path)
  artifact = memory.load(artifact_path, sha256=artifact_sha256)
  cases = longmem._load(FIXTURE)
  source = {
    "repository": "custom",
    "revision": "fixture-v1",
    "sha256": FIXTURE_SHA256,
    "size": FIXTURE.stat().st_size,
  }
  args = SimpleNamespace(
    source="memories",
    artifact=artifact_path,
    artifact_sha256=artifact_sha256,
  )
  _, grouped = longmem._load_memories(args, source=source, cases=cases)
  values = grouped["update"]
  hit = longmem.Hit(values[0].record.record_id)

  result = longmem._govern_memory(
    cases[1],
    values,
    (hit,),
    artifact=artifact,
    source=source,
    retriever="lexical",
    top_k=1,
    chars=40,
    lexical_weight=0,
  )

  assert result["selected_memory_ids"] == ()
  assert result["content"] == ""
  assert result["receipt"]["included_count"] == 0
  assert result["receipt"]["outcomes"][0]["selected"] is False
  assert result["receipt"]["outcomes"][0]["reason"] == "char_budget"


def test_oracle_retrieval_is_perfect_on_eligible_fixture_cases(tmp_path: Path) -> None:
  out = tmp_path / "oracle.json"
  _run(
    "run",
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--retriever",
    "oracle",
    "--candidates",
    "3",
    "--top-k",
    "1",
    "--out",
    str(out),
  )

  summary = json.loads(out.read_text())["summary"]
  assert summary["retrieval"]["recall_all@1"] == 1.0
  assert summary["kernel"]["recall_all@1"] == 1.0


@pytest.mark.parametrize("retriever", ["none", "recent", "full"])
def test_credential_free_baselines_run_on_the_fixture(tmp_path: Path, retriever: str) -> None:
  out = tmp_path / f"{retriever}.json"

  _run(
    "run",
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--retriever",
    retriever,
    "--out",
    str(out),
  )

  receipt = json.loads(out.read_text())
  assert receipt["config"]["retriever"] == retriever
  assert receipt["summary"]["cases"] == 3


def test_custom_dataset_requires_exact_identity(tmp_path: Path) -> None:
  completed = _run(
    "run",
    "--file",
    str(FIXTURE),
    "--sha256",
    "0" * 64,
    "--revision",
    "fixture-v1",
    "--out",
    str(tmp_path / "no.json"),
    check=False,
  )

  assert completed.returncode != 0
  assert completed.stderr.strip() == "dataset_sha256_mismatch"


def test_candidate_limit_can_exceed_the_old_kernel_route_bound(tmp_path: Path) -> None:
  completed = _run(
    "run",
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--candidates",
    "101",
    "--out",
    str(tmp_path / "no.json"),
    check=False,
  )

  ranking = json.loads((tmp_path / "no-ranking.json").read_text())

  assert completed.returncode == 0
  assert ranking["config"]["candidates"] == 101


def test_replay_preserves_more_than_one_hundred_upstream_routes() -> None:
  case = longmem._load(FIXTURE)[0]
  entries = tuple(
    longmem.Entry(
      source_id=f"route-{index}",
      benchmark_id=f"session-{index}",
      text=f"retrieval value {index}",
      at=case.asked_at,
      content=f"user: source value {index}",
      revision="fixture-v1",
    )
    for index in range(101)
  )
  hits = tuple(longmem.Hit(entry.source_id) for entry in entries)

  governed = longmem._govern(
    case,
    hits,
    entries=entries,
    retriever="lexical",
    top_k=101,
    chars=1_000_000,
    lexical_weight=0,
  )

  assert governed["selected_occurrence_ids"] == tuple(entry.source_id for entry in entries)
  assert governed["receipt"]["outcomes"][-1]["candidate_rank"] == 101


def test_full_turn_dense_indexing_is_explicit_and_dense_only(tmp_path: Path) -> None:
  case = longmem._load(FIXTURE)[0]
  default = longmem._session_entries(case)
  full_turns = longmem._session_entries(case, full_turns=True)
  completed = _run(
    "run",
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--retriever",
    "lexical",
    "--dense-full-turns",
    "--out",
    str(tmp_path / "no.json"),
    check=False,
  )

  assert "Congratulations." not in default[-1].text
  assert "assistant: Congratulations." in full_turns[-1].text
  assert completed.stderr.strip() == "dense_full_turns_requires_qdrant_sessions"


def test_role_preserving_chunks_are_bounded_and_keep_session_identity(tmp_path: Path) -> None:
  turn = longmem.Turn(
    role="assistant",
    content="alpha beta gamma delta",
  )
  chunks = longmem._turn_chunks(turn, max_chars=18)
  out = tmp_path / "chunks.json"
  contexts = tmp_path / "chunk-contexts.jsonl"

  _run(
    "run",
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--source",
    "chunks",
    "--chunk-chars",
    "48",
    "--retriever",
    "lexical",
    "--candidates",
    "20",
    "--top-k",
    "3",
    "--chars",
    "300",
    "--out",
    str(out),
    "--contexts",
    str(contexts),
  )

  receipt = json.loads(out.read_text())
  context = json.loads(contexts.read_text().splitlines()[0])
  degree = receipt["cases"][0]

  assert all(len(chunk) <= 18 for chunk in chunks)
  assert " ".join(chunk.removeprefix("assistant: ") for chunk in chunks) == turn.content
  assert receipt["config"]["source"] == "chunks"
  assert receipt["config"]["chunk_chars"] == 48
  assert receipt["config"]["retriever_identity"]["text"] == "role-preserving chunks"
  assert degree["selected_session_ids"][0] == "answer-1"
  assert all("#turn=" in chunk_id for chunk_id in degree["selected_chunk_ids"])
  assert context["selected_chunk_ids"] == degree["selected_chunk_ids"]
  assert "user: I graduated with a degree" in context["context"]


def test_chunk_size_is_explicit_and_chunk_only(tmp_path: Path) -> None:
  base = (
    "run",
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--out",
    str(tmp_path / "no.json"),
  )

  missing = _run(*base, "--source", "chunks", check=False)
  unrelated = _run(*base, "--chunk-chars", "100", check=False)
  too_small = _run(*base, "--source", "chunks", "--chunk-chars", "11", check=False)

  assert missing.stderr.strip() == "chunk_chars_required"
  assert unrelated.stderr.strip() == "chunk_chars_requires_chunks"
  assert too_small.stderr.strip() == "chunk_chars_invalid"


def test_episode_candidates_require_a_memory_run_and_nonnegative_bound(
  tmp_path: Path,
) -> None:
  base = (
    "run",
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--out",
    str(tmp_path / "no.json"),
  )

  without_memory = _run(*base, "--episodes", "1", check=False)
  negative = _run(*base, "--episodes", "-1", check=False)

  assert without_memory.stderr.strip() == "episode_candidates_require_memories"
  assert negative.stderr.strip() == "episode_candidate_limit_invalid"


def test_identical_inputs_have_one_semantic_run_identity(tmp_path: Path) -> None:
  reports = []
  receipts = []
  for index in range(2):
    out = tmp_path / f"receipt-{index}.json"
    completed = _run(
      "run",
      "--file",
      str(FIXTURE),
      "--sha256",
      FIXTURE_SHA256,
      "--revision",
      "fixture-v1",
      "--retriever",
      "lexical",
      "--limit",
      "1",
      "--out",
      str(out),
    )
    reports.append(json.loads(completed.stdout))
    receipt = json.loads(out.read_text())
    receipt.pop("measurements")
    receipt.pop("receipt_sha256")
    receipt["config"]["ranking"] = {
      "ranking_id": receipt["config"]["ranking"]["ranking_id"]
    }
    receipts.append(receipt)

  assert reports[0]["run_id"] == reports[1]["run_id"]
  assert receipts[0] == receipts[1]


def test_frozen_manifest_is_bound_before_windowing(tmp_path: Path) -> None:
  manifest = tmp_path / "manifest.json"
  source = {
    "repository": "custom",
    "revision": "fixture-v1",
    "path": FIXTURE,
    "sha256": FIXTURE_SHA256,
    "size": FIXTURE.stat().st_size,
  }
  value = case_manifest.build(
    longmem._load(FIXTURE),
    benchmark={
      "repository": longmem._BENCHMARK_REPOSITORY,
      "revision": longmem._BENCHMARK_REVISION,
    },
    dataset=source,
    revision="fixture-sample-v1",
    seed="fixture-seed-v1",
    cases_per_type=1,
    abstention_per_type=0,
  )
  manifest.write_bytes((json.dumps(value, sort_keys=True) + "\n").encode("utf-8"))
  out = tmp_path / "receipt.json"

  _run(
    "run",
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--manifest",
    str(manifest),
    "--limit",
    "1",
    "--out",
    str(out),
  )

  receipt = json.loads(out.read_text(encoding="utf-8"))
  selection = receipt["config"]["selection"]
  assert receipt["summary"]["cases"] == 1
  assert selection["mode"] == "manifest"
  assert selection["manifest"]["sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
  assert selection["manifest"]["cases"] == 2


def test_qdrant_mode_fails_with_one_exact_setup_instruction(tmp_path: Path) -> None:
  completed = _run(
    "run",
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--retriever",
    "qdrant-dense",
    "--limit",
    "1",
    "--out",
    str(tmp_path / "no.json"),
    check=False,
  )

  assert completed.returncode != 0
  assert completed.stderr.strip() == "qdrant_dependency_missing:run_with_uv_script"


@pytest.mark.parametrize(
  ("arguments", "error"),
  (
    (("--dense-batch", "32"), "dense_batch_requires_qdrant"),
    (("--retriever", "qdrant-dense", "--dense-batch", "0"), "dense_batch_invalid"),
    (("--retriever", "qdrant-dense", "--dense-batch", "257"), "dense_batch_invalid"),
  ),
)
def test_dense_batch_is_positive_bounded_and_qdrant_only(
  arguments: tuple[str, ...],
  error: str,
) -> None:
  args = longmem._parser().parse_args(("rank", *arguments, "--out", "ranking.json"))

  with pytest.raises(longmem.LongMemError, match=f"^{error}$"):
    longmem._validate_rank(args)


def test_mixed_qdrant_reuses_one_embedder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  artifact, artifact_sha256 = _artifact(tmp_path)
  embedders = []
  batch_sizes = []
  closed = []

  class FakeQdrant:
    def __init__(
      self,
      _cases,
      _entries,
      *,
      text,
      batch_size,
      embedder=None,
      **_options,
    ) -> None:
      self.embedder = embedder or object()
      self.identity = {
        "algorithm": "fake",
        "text": text,
        "index_batch_size": batch_size,
      }
      embedders.append(self.embedder)
      batch_sizes.append(batch_size)

    def retrieve(self, _case, entries, *, limit):
      return tuple(longmem.Hit(entry.source_id) for entry in entries[:limit])

    def close(self) -> None:
      closed.append(self)

  monkeypatch.setattr(longmem, "_Qdrant", FakeQdrant)
  ranking = tmp_path / "mixed-ranking.json"
  common = [
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--source",
    "memories",
    "--artifact",
    str(artifact),
    "--artifact-sha256",
    artifact_sha256,
  ]
  rank = longmem._parser().parse_args(
    [
      "rank",
      *common,
      "--retriever",
      "qdrant-dense",
      "--candidates",
      "3",
      "--episodes",
      "1",
      "--out",
      str(ranking),
    ]
  )
  longmem._rank(rank)
  select = longmem._parser().parse_args(
    [
      "select",
      *common,
      "--ranking",
      str(ranking),
      "--ranking-sha256",
      hashlib.sha256(ranking.read_bytes()).hexdigest(),
      "--depth",
      "2",
      "--out",
      str(tmp_path / "mixed.json"),
    ]
  )

  longmem._select(select)
  receipt = json.loads((tmp_path / "mixed.json").read_text())

  assert len(embedders) == 2
  assert embedders[0] is embedders[1]
  assert batch_sizes == [32, 32]
  assert receipt["config"]["retriever_identity"]["memories"]["index_batch_size"] == 32
  assert receipt["config"]["retriever_identity"]["episodes"]["index_batch_size"] == 32
  assert len(closed) == 2


def test_dense_ranking_replays_two_budgets_without_reembedding(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  initialized = []

  class FakeQdrant:
    def __init__(self, *_args, **_options) -> None:
      self.embedder = object()
      self.identity = {"algorithm": "fake-dense"}
      initialized.append(self)

    def retrieve(self, _case, entries, *, limit):
      return tuple(longmem.Hit(entry.source_id) for entry in entries[:limit])

    def close(self) -> None:
      pass

  monkeypatch.setattr(longmem, "_Qdrant", FakeQdrant)
  ranking = tmp_path / "dense-ranking.json"
  common = [
    "--file",
    str(FIXTURE),
    "--sha256",
    FIXTURE_SHA256,
    "--revision",
    "fixture-v1",
    "--limit",
    "1",
  ]
  rank = longmem._parser().parse_args(
    [
      "rank",
      *common,
      "--retriever",
      "qdrant-dense",
      "--candidates",
      "3",
      "--out",
      str(ranking),
    ]
  )
  longmem._rank(rank)
  ranking_sha256 = hashlib.sha256(ranking.read_bytes()).hexdigest()
  ranking_id = json.loads(ranking.read_text())["ranking_id"]
  monkeypatch.setattr(
    longmem,
    "_Qdrant",
    lambda *_args, **_kwargs: pytest.fail("selection_reembedded_ranking"),
  )

  for chars in (100, 10_000):
    out = tmp_path / f"selection-{chars}.json"
    replay = longmem._parser().parse_args(
      [
        "select",
        *common,
        "--ranking",
        str(ranking),
        "--ranking-sha256",
        ranking_sha256,
        "--depth",
        "3",
        "--chars",
        str(chars),
        "--out",
        str(out),
      ]
    )
    longmem._select(replay)
    receipt = json.loads(out.read_text())
    assert receipt["config"]["ranking"]["ranking_id"] == ranking_id
    assert receipt["measurements"]["index_seconds"] == 0.0
    assert receipt["measurements"]["query_seconds"] == 0.0

  assert len(initialized) == 1


def test_qdrant_index_uses_and_identifies_one_explicit_batch(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  model = tmp_path / "model"
  model.mkdir()
  (model / "weights").write_text("fixed")
  embedded = []
  upserts = []

  def embed(texts, *, batch_size):
    values = tuple(texts)
    embedded.append((values, batch_size))
    return tuple(
      SimpleNamespace(tolist=lambda index=index: [index])
      for index, _ in enumerate(values)
    )

  embedder = SimpleNamespace(
    embedding_size=1,
    model_name="fake",
    model=SimpleNamespace(_model_dir=model),
    embed=embed,
  )
  client = SimpleNamespace(
    create_collection=lambda *_args, **_kwargs: None,
    upsert=lambda _collection, *, points, wait: upserts.append((points, wait)),
  )

  models = SimpleNamespace(
    Distance=SimpleNamespace(COSINE="cosine"),
    VectorParams=lambda **values: values,
    PointStruct=lambda **values: values,
  )
  monkeypatch.setitem(
    sys.modules,
    "fastembed",
    SimpleNamespace(TextEmbedding=lambda *_args, **_kwargs: embedder),
  )
  monkeypatch.setitem(
    sys.modules,
    "qdrant_client",
    SimpleNamespace(QdrantClient=lambda _location: client, models=models),
  )
  monkeypatch.setattr(longmem, "version", lambda package: f"{package}-version")
  cases = longmem._load(FIXTURE)[:2]
  entries = {
    case.question_id: longmem._session_entries(case)[:3]
    for case in cases
  }

  qdrant = longmem._Qdrant(
    cases,
    entries,
    hybrid=False,
    model="fake",
    cache=tmp_path / "cache",
    text="user turns",
    batch_size=2,
  )

  assert qdrant.identity["index_batch_size"] == 2
  assert [len(values) for values, _ in embedded] == [2, 2, 2]
  assert {batch_size for _, batch_size in embedded} == {2}
  assert [len(points) for points, _ in upserts] == [2, 2, 2]


def test_governance_rejects_a_retrieval_result_from_another_case() -> None:
  case = longmem._load(FIXTURE)[0]

  with pytest.raises(longmem.LongMemError, match="^retrieval_result_scope_mismatch$"):
    longmem._govern(
      case,
      (longmem.Hit("foreign"),),
      retriever="lexical",
      top_k=1,
      chars=100,
      lexical_weight=0,
    )


def test_retrieval_uses_user_text_but_selection_retains_the_full_session() -> None:
  session = longmem._load(FIXTURE)[0].sessions[2]

  assert session.text == "I graduated with a degree in Business Administration."
  assert session.content.endswith("assistant: Congratulations.")


def test_hybrid_fusion_is_bounded_and_deterministic() -> None:
  case = longmem._load(FIXTURE)[0]
  first, second, third = (longmem.Hit(session.source_id) for session in case.sessions)

  fused = longmem._rrf(
    case,
    longmem.Ranking("dense", (first, second)),
    longmem.Ranking("lexical", (second, third)),
    limit=3,
  )

  assert tuple(hit.source_id for hit in fused) == (
    second.source_id,
    first.source_id,
    third.source_id,
  )
  assert fused[0].paths == (
    longmem.RankedPath(lane="dense", rank=2, signal="retrieved"),
    longmem.RankedPath(lane="lexical", rank=1, signal="retrieved"),
  )
  assert fused[2].paths == (
    longmem.RankedPath(lane="lexical", rank=2, signal="retrieved"),
  )


def test_hybrid_component_paths_survive_governed_selection() -> None:
  case = longmem._load(FIXTURE)[0]
  hit = longmem.Hit(
    case.sessions[0].source_id,
    (
      longmem.RankedPath(lane="qdrant-dense", rank=3, signal="retrieved"),
      longmem.RankedPath(lane="lexical", rank=1, signal="retrieved"),
    ),
  )

  result = longmem._govern(
    case,
    (hit,),
    retriever="qdrant-hybrid",
    top_k=1,
    chars=10_000,
    lexical_weight=0,
  )
  plain = longmem._govern(
    case,
    (longmem.Hit(hit.source_id),),
    retriever="qdrant-hybrid",
    top_k=1,
    chars=10_000,
    lexical_weight=0,
  )

  assert result["selected_occurrence_ids"] == plain["selected_occurrence_ids"]
  assert result["content"] == plain["content"]
  assert result["receipt"]["outcomes"][0]["paths"] == (
    {
      "lane": "qdrant-hybrid",
      "rank": 1,
      "signal": "qdrant-hybrid",
      "relation": None,
    },
    {
      "lane": "qdrant-dense",
      "rank": 3,
      "signal": "retrieved",
      "relation": None,
    },
    {
      "lane": "lexical",
      "rank": 1,
      "signal": "retrieved",
      "relation": None,
    },
  )


def test_hybrid_fusion_rejects_duplicate_component_identity() -> None:
  case = longmem._load(FIXTURE)[0]
  hit = longmem.Hit(case.sessions[0].source_id)

  with pytest.raises(longmem.LongMemError, match="^rrf_ranking_identity_duplicated$"):
    longmem._rrf(case, longmem.Ranking("dense", (hit, hit)), limit=1)


def _artifact(tmp_path: Path, *, extractor: Path = EXTRACTOR) -> tuple[Path, str]:
  path = tmp_path / "memory.json"
  subprocess.run(
    [
      sys.executable,
      "memory.py",
      "--file",
      str(FIXTURE),
      "--sha256",
      FIXTURE_SHA256,
      "--revision",
      "fixture-v1",
      "--extractor",
      str(extractor),
      "--extractor-sha256",
      hashlib.sha256(extractor.read_bytes()).hexdigest(),
      "--out",
      str(path),
    ],
    cwd=ROOT,
    check=True,
    capture_output=True,
    text=True,
  )
  return path, hashlib.sha256(path.read_bytes()).hexdigest()


def _keys(value: Any) -> set[str]:
  if isinstance(value, dict):
    return set(value) | {key for item in value.values() for key in _keys(item)}
  if isinstance(value, list):
    return {key for item in value for key in _keys(item)}
  return set()


def _resign_ranking(value: dict[str, Any]) -> None:
  semantic = {
    key: value[key]
    for key in ("schema", "benchmark", "dataset", "config", "cases")
  }
  value["ranking_id"] = longmem._digest(semantic)
  value["receipt_sha256"] = longmem._digest(
    {key: item for key, item in value.items() if key != "receipt_sha256"}
  )


def _source_backed_artifact(tmp_path: Path) -> tuple[Path, str]:
  case = memory._sources(longmem._load(FIXTURE))[1]
  session = next(session for session in case.sessions if session.source_id == "1:new-color")
  header = {
    "type": "extractor",
    "schema": "agos-memory-lab-extractor-v2",
    "name": "agos-memory-lab",
    "revision": "longmem-source-backed-v1",
    "config": {"availability": "causal", "mode": "fixture-source-backed"},
  }
  rows = [
    {
      "type": "proposal",
      "case_id": "update",
      "source_id": session.source_id,
      "session_date": session.date,
      "source_digest": memory.source_digest(session.content),
      "ordinal": ordinal,
      "proposal_id": f"green-{ordinal}",
      "kind": kind,
      "text": text,
      "evidence": [{"turn_index": 0, "quote": "My favorite color is now green."}],
      "state_key": None,
    }
    for ordinal, (kind, text) in enumerate(
      (
        ("preference", "The user's current favorite color is green."),
        ("fact", "Green is the color the user currently identifies as a favorite."),
      ),
      start=1,
    )
  ]
  extractor = tmp_path / "source-backed-extractor.jsonl"
  extractor.write_text(
    "".join(f"{json.dumps(value, sort_keys=True)}\n" for value in [header, *rows])
  )
  return _artifact(tmp_path, extractor=extractor)


def _run(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
  assert args[0] == "run"
  common_names = {
    "--dataset",
    "--file",
    "--sha256",
    "--revision",
    "--data",
    "--manifest",
    "--source",
    "--chunk-chars",
    "--artifact",
    "--artifact-sha256",
    "--offset",
    "--limit",
  }
  rank_names = {
    "--retriever",
    "--candidates",
    "--episodes",
    "--model",
    "--dense-batch",
    "--cache",
  }
  select_names = {"--chars", "--lexical-weight", "--out", "--contexts"}
  common = []
  rank = []
  select = []
  depth = "10"
  index = 1
  while index < len(args):
    name = args[index]
    if name == "--dense-full-turns":
      rank.append(name)
      index += 1
      continue
    if index + 1 >= len(args):
      raise AssertionError(f"test_argument_value_missing:{name}")
    value = args[index + 1]
    if name in common_names:
      common.extend((name, value))
    elif name in rank_names:
      rank.extend((name, value))
    elif name in select_names:
      select.extend((name, value))
    elif name == "--top-k":
      depth = value
    else:
      raise AssertionError(f"test_argument_unknown:{name}")
    index += 2
  out = Path(select[select.index("--out") + 1])
  ranking = out.with_name(f"{out.stem}-ranking.json")
  acquired = _command(
    "rank",
    *common,
    *rank,
    "--out",
    str(ranking),
    check=check,
  )
  if acquired.returncode != 0:
    return acquired
  return _command(
    "select",
    *common,
    "--ranking",
    str(ranking),
    "--ranking-sha256",
    hashlib.sha256(ranking.read_bytes()).hexdigest(),
    "--depth",
    depth,
    *select,
    check=check,
  )


def _command(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
  return subprocess.run(
    [sys.executable, "longmem.py", *args],
    cwd=ROOT,
    check=check,
    capture_output=True,
    text=True,
  )
