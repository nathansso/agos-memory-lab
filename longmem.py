# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "agos-memory==0.1.0",
#   "fastembed==0.7.4",
#   "qdrant-client[fastembed]==1.17.1",
#   "rank-bm25==0.2.2",
# ]
# ///
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING, Any, Literal

from agos_memory.retain import retain
from agos_memory.select import select
from agos_memory.support import source_digest, support
from agos_memory.types import (
  Omit,
  Omitted,
  ReopenedSource,
  RetentionPolicy,
  RetentionState,
  Selected,
  SelectionItem,
  SelectionLimits,
  SelectionPath,
  SelectionPolicy,
  SelectionPriority,
  SelectionRoute,
)
from rank_bm25 import BM25Okapi

import case_manifest

if TYPE_CHECKING:
  import memory


_DATASET_REPOSITORY = "xiaowu0162/longmemeval-cleaned"
_DATASET_REVISION = "98d7416c24c778c2fee6e6f3006e7a073259d48f"
_BENCHMARK_REPOSITORY = "xiaowu0162/LongMemEval"
_BENCHMARK_REVISION = "9e0b455f4ef0e2ab8f2e582289761153549043fc"
_DATASETS = {
  "s": {
    "file": "longmemeval_s_cleaned.json",
    "sha256": "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442",
    "size": 277_383_467,
  },
  "oracle": {
    "file": "longmemeval_oracle.json",
    "sha256": "821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c",
    "size": 15_388_478,
  },
}
_CUTS = (1, 3, 5, 10, 50)
_DEFAULT_DENSE_BATCH = 32
_MAX_DENSE_BATCH = 256
_MAX_ROUTE_RANK = 100
_RANKING_SCHEMA = "agos-memory-lab-longmem-ranking-v1"
_SELECTION_SCHEMA = "agos-memory-lab-longmem-v2"
_Retriever = Literal["none", "recent", "full", "lexical", "oracle", "qdrant-dense", "qdrant-hybrid"]
_Source = Literal["sessions", "chunks", "memories"]


@dataclass(frozen=True, slots=True)
class Turn:
  role: str
  content: str


@dataclass(frozen=True, slots=True)
class Session:
  source_id: str
  benchmark_id: str
  date: str
  at: datetime
  text: str
  content: str
  turns: tuple[Turn, ...]


@dataclass(frozen=True, slots=True)
class Case:
  question_id: str
  question_type: str
  question: str
  question_date: str
  asked_at: datetime
  sessions: tuple[Session, ...]
  answer_session_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RankedPath:
  lane: str
  rank: int
  signal: str
  relation: str | None = None


@dataclass(frozen=True, slots=True)
class Hit:
  source_id: str
  paths: tuple[RankedPath, ...] = ()


@dataclass(frozen=True, slots=True)
class Ranking:
  lane: str
  hits: tuple[Hit, ...]


@dataclass(frozen=True, slots=True)
class Entry:
  source_id: str
  benchmark_id: str
  text: str
  at: datetime
  content: str = ""
  revision: str = ""


@dataclass(frozen=True, slots=True)
class Memory:
  record: memory.Record
  session: Session


@dataclass(frozen=True, slots=True)
class Corpus:
  source: dict[str, Any]
  artifact: memory.Artifact | None
  cases: tuple[Case, ...]
  selection: dict[str, Any] | None
  memories: dict[str, tuple[Memory, ...]]
  entries: dict[str, tuple[Entry, ...]]
  dense_entries: dict[str, tuple[Entry, ...]]
  episode_entries: dict[str, tuple[Entry, ...]]


class LongMemError(Exception):
  pass


def main() -> None:
  parser = _parser()
  args = parser.parse_args()
  try:
    if args.command == "fetch":
      _fetch(args)
    elif args.command == "rank":
      _rank(args)
    elif args.command == "select":
      _select(args)
    else:
      parser.error("command_required")
  except LongMemError as exc:
    raise SystemExit(str(exc)) from exc


def _parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Run reproducible LongMemEval retrieval experiments.")
  commands = parser.add_subparsers(dest="command")

  fetch = commands.add_parser("fetch", help="Download and verify one pinned official dataset.")
  fetch.add_argument("--dataset", choices=tuple(_DATASETS), default="s")
  fetch.add_argument("--data", type=Path, default=Path("data"))

  rank = commands.add_parser("rank", help="Acquire one immutable candidate ranking.")
  _add_corpus_arguments(rank)
  rank.add_argument("--retriever", choices=_Retriever.__args__, default="lexical")
  rank.add_argument(
    "--candidates",
    type=int,
    default=100,
    help="Maximum ranked candidates per case; 0 means every available candidate.",
  )
  rank.add_argument(
    "--episodes",
    type=int,
    default=0,
    help="Current raw-session candidates per memory case; defaults to 0.",
  )
  rank.add_argument("--model", default="BAAI/bge-small-en-v1.5", help="FastEmbed dense model.")
  rank.add_argument(
    "--dense-batch",
    type=int,
    help=f"Qdrant index batch size; 1-{_MAX_DENSE_BATCH}, defaults to {_DEFAULT_DENSE_BATCH}.",
  )
  rank.add_argument(
    "--dense-full-turns",
    action="store_true",
    help="Embed user and assistant turns for dense session retrieval; the default embeds user turns only.",
  )
  rank.add_argument("--cache", type=Path, default=Path("data/models"))
  rank.add_argument("--out", type=Path, required=True)

  replay = commands.add_parser("select", help="Replay a frozen ranking through governed selection.")
  _add_corpus_arguments(replay)
  replay.add_argument("--ranking", type=Path, required=True)
  replay.add_argument("--ranking-sha256", required=True)
  replay.add_argument("--depth", type=int, required=True)
  replay.add_argument("--chars", type=int, default=180_000, help="Maximum kernel context characters.")
  replay.add_argument("--lexical-weight", type=int, default=0, help="Kernel lexical reranking weight.")
  replay.add_argument("--out", type=Path, required=True)
  replay.add_argument("--contexts", type=Path, help="Optional gold-free selected context JSONL.")
  return parser


def _add_corpus_arguments(parser: argparse.ArgumentParser) -> None:
  source = parser.add_mutually_exclusive_group()
  source.add_argument("--dataset", choices=tuple(_DATASETS), help="Pinned corpus; defaults to s.")
  source.add_argument("--file", type=Path, help="Custom LongMemEval-shaped JSON file.")
  parser.add_argument("--sha256", help="Required SHA-256 for --file.")
  parser.add_argument("--revision", help="Required immutable identity for --file.")
  parser.add_argument("--data", type=Path, default=Path("data"))
  parser.add_argument("--manifest", type=Path, help="Frozen case manifest applied before offset and limit.")
  parser.add_argument("--source", choices=_Source.__args__, default="sessions")
  parser.add_argument(
    "--chunk-chars",
    type=int,
    help="Maximum role-prefixed source characters per chunk; required for chunks.",
  )
  parser.add_argument("--artifact", type=Path, help="Required source-linked artifact for memories.")
  parser.add_argument("--artifact-sha256", help="Required artifact SHA-256 for memories.")
  parser.add_argument("--offset", type=int, default=0, help="First corpus case; defaults to 0.")
  parser.add_argument("--limit", type=int, default=0, help="Number of cases; 0 means all.")


def _fetch(args: argparse.Namespace) -> None:
  spec = _DATASETS[args.dataset]
  target = args.data / spec["file"]
  if target.exists():
    _verify_file(target, sha256=spec["sha256"], size=spec["size"])
    print(json.dumps({"dataset": args.dataset, "path": str(target), "status": "current"}, sort_keys=True))
    return

  args.data.mkdir(parents=True, exist_ok=True)
  partial = target.with_suffix(f"{target.suffix}.part")
  url = (
    f"https://huggingface.co/datasets/{_DATASET_REPOSITORY}/resolve/"
    f"{_DATASET_REVISION}/{spec['file']}?download=true"
  )
  request = urllib.request.Request(url, headers={"User-Agent": "agos-memory-lab/0.0.0"})
  digest = hashlib.sha256()
  size = 0
  try:
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
      while chunk := response.read(1024 * 1024):
        output.write(chunk)
        digest.update(chunk)
        size += len(chunk)
  except OSError as exc:
    raise LongMemError(f"dataset_download_failed:{exc}") from exc
  if size != spec["size"] or digest.hexdigest() != spec["sha256"]:
    partial.unlink(missing_ok=True)
    raise LongMemError("dataset_download_identity_mismatch")
  os.replace(partial, target)
  print(json.dumps({"dataset": args.dataset, "path": str(target), "status": "downloaded"}, sort_keys=True))


def _rank(args: argparse.Namespace) -> None:
  _validate_rank(args)
  started = time.perf_counter()
  loaded = time.perf_counter()
  corpus = _corpus(args, episodes=args.episodes)
  load_seconds = time.perf_counter() - loaded

  qdrant = None
  episode_qdrant = None
  index_seconds = 0.0
  if args.retriever.startswith("qdrant-"):
    dense_batch = args.dense_batch or _DEFAULT_DENSE_BATCH
    indexed = time.perf_counter()
    qdrant = _Qdrant(
      corpus.cases,
      corpus.dense_entries,
      hybrid=args.retriever == "qdrant-hybrid",
      model=args.model,
      cache=args.cache,
      text=_retrieval_text(args, corpus),
      batch_size=dense_batch,
    )
    if args.episodes:
      try:
        episode_qdrant = _Qdrant(
          corpus.cases,
          corpus.episode_entries,
          hybrid=args.retriever == "qdrant-hybrid",
          model=args.model,
          cache=args.cache,
          text="user turns",
          batch_size=dense_batch,
          embedder=qdrant.embedder,
        )
      except Exception:
        qdrant.close()
        raise
    index_seconds = time.perf_counter() - indexed

  primary_identity = (
    qdrant.identity
    if qdrant is not None
    else _retriever_identity(args.retriever, text=_retrieval_text(args, corpus))
  )
  retriever_identity = (
    {
      "memories": primary_identity,
      "episodes": (
        episode_qdrant.identity
        if episode_qdrant is not None
        else _retriever_identity(args.retriever, text="user turns")
      ),
    }
    if args.episodes
    else primary_identity
  )
  query_seconds = 0.0
  cases = []
  try:
    for case in corpus.cases:
      entries = corpus.entries[case.question_id]
      queried = time.perf_counter()
      limit = _candidate_limit(args.candidates, len(entries))
      hits = (
        qdrant.retrieve(case, entries, limit=limit)
        if qdrant is not None
        else _retrieve_entries(case, entries, retriever=args.retriever, limit=limit)
      )
      episode_entries = corpus.episode_entries.get(case.question_id, ())
      episode_hits = (
        (
          episode_qdrant.retrieve(case, episode_entries, limit=min(args.episodes, len(episode_entries)))
          if episode_qdrant is not None
          else _retrieve_episodes(
            case,
            episode_entries,
            retriever=args.retriever,
            limit=args.episodes,
          )
        )
        if args.episodes
        else ()
      )
      query_seconds += time.perf_counter() - queried
      cases.append(
        {
          "question_id": case.question_id,
          "candidates": _frozen_hits(hits, retriever=args.retriever),
          "episode_candidates": _frozen_hits(episode_hits, retriever=args.retriever),
        }
      )
  finally:
    if qdrant is not None:
      qdrant.close()
    if episode_qdrant is not None:
      episode_qdrant.close()

  semantic = {
    "schema": _RANKING_SCHEMA,
    "benchmark": {
      "repository": _BENCHMARK_REPOSITORY,
      "revision": _BENCHMARK_REVISION,
    },
    "dataset": _dataset_identity(corpus.source),
    "config": {
      **_corpus_config(args, corpus),
      "candidates": args.candidates,
      "retriever": args.retriever,
      "retriever_identity": retriever_identity,
    },
    "cases": cases,
  }
  ranking_id = _digest(semantic)
  receipt = {
    **semantic,
    "ranking_id": ranking_id,
    "measurements": {
      "load_seconds": round(load_seconds, 6),
      "index_seconds": round(index_seconds, 6),
      "query_seconds": round(query_seconds, 6),
      "total_seconds": round(time.perf_counter() - started, 6),
    },
  }
  receipt = {**receipt, "receipt_sha256": _digest(receipt)}
  _write(args.out, receipt)
  print(
    json.dumps(
      {
        "out": str(args.out),
        "ranking_id": ranking_id,
        "sha256": _file_digest(args.out),
        "cases": len(cases),
      },
      indent=2,
      sort_keys=True,
    )
  )


def _corpus(args: argparse.Namespace, *, episodes: int) -> Corpus:
  source = _source(args)
  _verify_file(source["path"], sha256=source["sha256"], size=source["size"])
  all_cases = _load(source["path"])
  artifact, memories = _load_memories(args, source=source, cases=all_cases)
  cases, selection = _select_cases(all_cases, args=args, source=source)
  entries = {
    case.question_id: (
      _memory_entries(memories.get(case.question_id, ()))
      if artifact is not None
      else _chunk_entries(case, max_chars=args.chunk_chars)
      if args.source == "chunks"
      else _session_entries(case)
    )
    for case in cases
  }
  dense_entries = (
    {case.question_id: _session_entries(case, full_turns=True) for case in cases}
    if getattr(args, "dense_full_turns", False)
    else entries
  )
  episode_entries = (
    {
      case.question_id: _episode_entries(
        case,
        availability=artifact.availability if artifact is not None else "released",
      )
      for case in cases
    }
    if episodes
    else {}
  )
  return Corpus(
    source=source,
    artifact=artifact,
    cases=cases,
    selection=selection,
    memories=memories,
    entries=entries,
    dense_entries=dense_entries,
    episode_entries=episode_entries,
  )


def _retrieval_text(args: argparse.Namespace, corpus: Corpus) -> str:
  if corpus.artifact is not None:
    return "memory text"
  if args.source == "chunks":
    return "role-preserving chunks"
  return "full turns" if getattr(args, "dense_full_turns", False) else "user turns"


def _candidate_limit(requested: int, available: int) -> int:
  return available if requested == 0 else min(requested, available)


def _frozen_hits(hits: tuple[Hit, ...], *, retriever: str) -> tuple[dict[str, Any], ...]:
  return tuple(
    {
      "source_id": hit.source_id,
      "route": {
        "lane": retriever,
        "rank": rank,
        "signal": retriever,
      },
      "paths": tuple(_path(path) for path in hit.paths),
    }
    for rank, hit in enumerate(hits, start=1)
  )


def _path(path: RankedPath) -> dict[str, Any]:
  return {
    "lane": path.lane,
    "rank": path.rank,
    "signal": path.signal,
    "relation": path.relation,
  }


def _corpus_config(args: argparse.Namespace, corpus: Corpus) -> dict[str, Any]:
  config: dict[str, Any] = {
    "source": args.source,
    "offset": args.offset,
    "limit": len(corpus.cases),
  }
  if corpus.selection is not None:
    config["selection"] = corpus.selection
  if corpus.artifact is not None:
    config["artifact"] = corpus.artifact.identity
  elif args.source == "chunks":
    config["chunk_chars"] = args.chunk_chars
  episodes = getattr(args, "episodes", 0)
  if episodes:
    config["episodes"] = episodes
  if getattr(args, "dense_full_turns", False):
    config["dense_full_turns"] = True
  return config


def _dataset_identity(source: dict[str, Any]) -> dict[str, Any]:
  return {
    "repository": source["repository"],
    "revision": source["revision"],
    "file": source["path"].name,
    "sha256": source["sha256"],
    "size": source["size"],
  }


def _select(args: argparse.Namespace) -> None:
  _validate_select(args)
  started = time.perf_counter()
  loaded = time.perf_counter()
  ranking = _load_ranking(args.ranking, sha256=args.ranking_sha256)
  rank_config = ranking["config"]
  episodes = rank_config.get("episodes", 0)
  corpus = _corpus(args, episodes=episodes)
  _bind_ranking(ranking, corpus=corpus, args=args)
  ranked_cases = {value["question_id"]: value for value in ranking["cases"]}
  load_seconds = time.perf_counter() - loaded
  kernel_seconds = 0.0
  source = corpus.source
  artifact = corpus.artifact
  cases = corpus.cases
  memories_by_case = corpus.memories
  entries_by_case = corpus.entries
  retriever = rank_config["retriever"]
  results: list[dict[str, Any]] = []
  contexts: list[dict[str, Any]] = []
  for case in cases:
    entries = entries_by_case[case.question_id]
    frozen = ranked_cases[case.question_id]
    ranked_hits = _thaw_hits(
      frozen["candidates"],
      retriever=retriever,
      allowed={entry.source_id for entry in entries},
    )
    hits = ranked_hits[: args.depth]
    depth_omissions = tuple(
      {
        "source_id": hit.source_id,
        "rank": rank,
        "reason": "retrieval_depth",
      }
      for rank, hit in enumerate(ranked_hits[args.depth :], start=args.depth + 1)
    )
    episode_hits = _thaw_hits(
      frozen["episode_candidates"],
      retriever=retriever,
      allowed={entry.source_id for entry in corpus.episode_entries.get(case.question_id, ())},
    )

    governed = time.perf_counter()
    if artifact is None:
      kernel = _govern(
        case,
        hits,
        entries=entries,
        retriever=retriever,
        top_k=args.depth,
        chars=args.chars,
        lexical_weight=args.lexical_weight,
      )
    else:
      kernel = _govern_memory(
        case,
        memories_by_case.get(case.question_id, ()),
        hits,
        episode_hits=episode_hits,
        artifact=artifact,
        source=source,
        retriever=retriever,
        top_k=args.depth,
        chars=args.chars,
        lexical_weight=args.lexical_weight,
      )
    kernel_seconds += time.perf_counter() - governed
    raw_ids = tuple(hit.source_id for hit in hits)
    if artifact is None:
      by_id = {entry.source_id: entry for entry in entries}
      raw_benchmark_ids = tuple(by_id[source_id].benchmark_id for source_id in raw_ids)
      selected_ids = kernel["selected_occurrence_ids"]
      selected_benchmark_ids = tuple(by_id[source_id].benchmark_id for source_id in selected_ids)
      if args.source == "chunks":
        raw_benchmark_ids = _unique(raw_benchmark_ids)
        selected_benchmark_ids = _unique(selected_benchmark_ids)
        context_ids = {"selected_chunk_ids": selected_ids}
        result_ids = {
          "retrieved_chunk_ids": raw_ids,
          "retrieved_session_ids": raw_benchmark_ids,
          "selected_chunk_ids": selected_ids,
          "selected_session_ids": selected_benchmark_ids,
        }
      else:
        context_ids = {"selected_occurrence_ids": selected_ids}
        result_ids = {
          "retrieved_occurrence_ids": raw_ids,
          "retrieved_session_ids": raw_benchmark_ids,
          "selected_occurrence_ids": selected_ids,
          "selected_session_ids": selected_benchmark_ids,
        }
    else:
      by_id = {
        value.record.record_id: value
        for value in memories_by_case.get(case.question_id, ())
      }
      selected_ids = kernel["selected_memory_ids"]
      episode_raw_ids = tuple(hit.source_id for hit in episode_hits)
      episode_selected_ids = kernel["selected_episode_occurrence_ids"]
      raw_sources = tuple(by_id[record_id].session.source_id for record_id in raw_ids)
      selected_sources = tuple(by_id[record_id].session.source_id for record_id in selected_ids)
      raw_benchmark_ids = _unique(
        tuple(by_id[record_id].session.benchmark_id for record_id in raw_ids)
        + tuple(_benchmark_id(case, source_id) for source_id in episode_raw_ids)
      )
      selected_benchmark_ids = _unique(
        tuple(by_id[record_id].session.benchmark_id for record_id in selected_ids)
        + tuple(_benchmark_id(case, source_id) for source_id in episode_selected_ids)
      )
      context_ids = {
        "selected_memory_ids": selected_ids,
        "selected_source_occurrence_ids": selected_sources,
      }
      result_ids = {
        "retrieved_memory_ids": raw_ids,
        "retrieved_source_occurrence_ids": raw_sources,
        "retrieved_session_ids": raw_benchmark_ids,
        "selected_memory_ids": selected_ids,
        "selected_source_occurrence_ids": selected_sources,
        "selected_session_ids": selected_benchmark_ids,
      }
      if episodes:
        episode_fields = {
          "retrieved_episode_occurrence_ids": episode_raw_ids,
          "selected_episode_occurrence_ids": episode_selected_ids,
          "episode_omissions": tuple(
            {
              "source_occurrence_id": session.source_id,
              "reason": "after_cutoff",
            }
            for session in case.sessions
            if artifact.availability == "causal" and session.at > case.asked_at
          ),
        }
        context_ids = {
          **context_ids,
          "selected_episode_occurrence_ids": episode_selected_ids,
        }
        result_ids = {**result_ids, **episode_fields}
    contexts.append(
      {
        "question_id": case.question_id,
        "question": case.question,
        "question_date": case.question_date,
        **context_ids,
        "context": kernel["content"],
        "context_sha256": kernel["receipt"]["content_sha256"],
      }
    )
    results.append(
      {
        "question_id": case.question_id,
        "question_type": case.question_type,
        "abstention": case.question_id.endswith("_abs"),
        "answer_session_ids": case.answer_session_ids,
        "depth_omissions": depth_omissions,
        **result_ids,
        "metrics": {
          "retrieval": _metrics(raw_benchmark_ids, case.answer_session_ids),
          "kernel": _metrics(selected_benchmark_ids, case.answer_session_ids),
        },
        "kernel": kernel["receipt"],
      }
    )

  config = {
    **_corpus_config(args, corpus),
    "retriever": retriever,
    "retriever_identity": rank_config["retriever_identity"],
    "ranking": {
      "file": args.ranking.name,
      "sha256": args.ranking_sha256,
      "ranking_id": ranking["ranking_id"],
    },
    "depth": args.depth,
    "chars": args.chars,
    "lexical_weight": args.lexical_weight,
  }
  if episodes:
    config["episodes"] = episodes
  summary = _summary(results)
  semantic = {
    "schema": _SELECTION_SCHEMA,
    "benchmark": {
      "repository": _BENCHMARK_REPOSITORY,
      "revision": _BENCHMARK_REVISION,
    },
    "dataset": _dataset_identity(source),
    "kernel": version("agos-memory"),
    "config": config,
    "summary": summary,
    "cases": results,
  }
  run_id = _digest(_selection_identity(semantic))
  context_output = None
  if args.contexts is not None:
    context_output = {
      "file": args.contexts.name,
      "sha256": _write_jsonl(
        args.contexts,
        [{**context, "run_id": run_id} for context in contexts],
      ),
    }
  receipt = {
    **semantic,
    "run_id": run_id,
    "measurements": {
      "load_seconds": round(load_seconds, 6),
      "index_seconds": 0.0,
      "query_seconds": 0.0,
      "kernel_seconds": round(kernel_seconds, 6),
      "total_seconds": round(time.perf_counter() - started, 6),
    },
    "contexts": context_output,
  }
  receipt = {**receipt, "receipt_sha256": _digest(receipt)}
  _write(args.out, receipt)
  print(
    json.dumps(
      {
        "out": str(args.out),
        "contexts": str(args.contexts) if args.contexts is not None else None,
        "run_id": run_id,
        "summary": receipt["summary"],
      },
      indent=2,
      sort_keys=True,
    )
  )


def _load_ranking(path: Path, *, sha256: str) -> dict[str, Any]:
  try:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
      raise LongMemError("ranking_sha256_mismatch")
    value = json.loads(raw, parse_constant=_invalid_constant)
  except LongMemError:
    raise
  except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
    raise LongMemError(f"ranking_read_failed:{exc}") from exc
  expected = {
    "schema",
    "benchmark",
    "dataset",
    "config",
    "cases",
    "ranking_id",
    "measurements",
    "receipt_sha256",
  }
  if not isinstance(value, dict) or set(value) != expected or value.get("schema") != _RANKING_SCHEMA:
    raise LongMemError("ranking_shape_invalid")
  receipt_sha256 = value["receipt_sha256"]
  if not _sha256(receipt_sha256):
    raise LongMemError("ranking_receipt_identity_invalid")
  body = {key: item for key, item in value.items() if key != "receipt_sha256"}
  if receipt_sha256 != _digest(body):
    raise LongMemError("ranking_receipt_identity_mismatch")
  semantic = {
    key: value[key]
    for key in ("schema", "benchmark", "dataset", "config", "cases")
  }
  if not _sha256(value["ranking_id"]):
    raise LongMemError("ranking_identity_invalid")
  if value["ranking_id"] != _digest(semantic):
    raise LongMemError("ranking_identity_mismatch")
  if not isinstance(value["config"], dict) or not isinstance(value["cases"], list):
    raise LongMemError("ranking_shape_invalid")
  measurements = value["measurements"]
  if (
    not isinstance(measurements, dict)
    or set(measurements) != {"load_seconds", "index_seconds", "query_seconds", "total_seconds"}
    or any(
      isinstance(item, bool) or not isinstance(item, (int, float)) or item < 0
      for item in measurements.values()
    )
  ):
    raise LongMemError("ranking_measurements_invalid")
  return value


def _bind_ranking(
  ranking: dict[str, Any],
  *,
  corpus: Corpus,
  args: argparse.Namespace,
) -> None:
  if ranking["benchmark"] != {
    "repository": _BENCHMARK_REPOSITORY,
    "revision": _BENCHMARK_REVISION,
  }:
    raise LongMemError("ranking_benchmark_mismatch")
  if ranking["dataset"] != _dataset_identity(corpus.source):
    raise LongMemError("ranking_dataset_mismatch")
  config = ranking["config"]
  required = {"source", "offset", "limit", "candidates", "retriever", "retriever_identity"}
  optional = {"selection", "artifact", "chunk_chars", "episodes", "dense_full_turns"}
  if not required <= set(config) or not set(config) <= required | optional:
    raise LongMemError("ranking_config_invalid")
  expected_scope = _corpus_config(args, corpus)
  actual_scope = {key: config.get(key) for key in expected_scope}
  if actual_scope != expected_scope:
    raise LongMemError("ranking_scope_mismatch")
  if set(config) - required - set(expected_scope) - {"episodes", "dense_full_turns"}:
    raise LongMemError("ranking_config_invalid")
  candidates = config["candidates"]
  retriever = config["retriever"]
  episodes = config.get("episodes", 0)
  if (
    isinstance(candidates, bool)
    or not isinstance(candidates, int)
    or candidates < 0
    or retriever not in _Retriever.__args__
    or not isinstance(config["retriever_identity"], dict)
    or isinstance(episodes, bool)
    or not isinstance(episodes, int)
    or episodes < 0
    or episodes > args.depth
    or (episodes and args.source != "memories")
    or (config.get("dense_full_turns", False) and (not retriever.startswith("qdrant-") or args.source != "sessions"))
  ):
    raise LongMemError("ranking_config_invalid")
  if episodes and args.depth > _MAX_ROUTE_RANK:
    raise LongMemError("episode_replay_depth_exceeds_route_limit")
  if not retriever.startswith("qdrant-"):
    expected_identity = (
      {
        "memories": _retriever_identity(retriever, text=_ranking_text(config)),
        "episodes": _retriever_identity(retriever, text="user turns"),
      }
      if episodes
      else _retriever_identity(retriever, text=_ranking_text(config))
    )
    if config["retriever_identity"] != expected_identity:
      raise LongMemError("ranking_retriever_identity_mismatch")
  expected_ids = tuple(case.question_id for case in corpus.cases)
  case_ids = tuple(
    value.get("question_id") if isinstance(value, dict) else None
    for value in ranking["cases"]
  )
  if case_ids != expected_ids or len(case_ids) != len(set(case_ids)):
    raise LongMemError("ranking_case_scope_mismatch")
  for case, value in zip(corpus.cases, ranking["cases"], strict=True):
    if set(value) != {"question_id", "candidates", "episode_candidates"}:
      raise LongMemError("ranking_case_shape_invalid")
    primary = _thaw_hits(
      value["candidates"],
      retriever=retriever,
      allowed={entry.source_id for entry in corpus.entries[case.question_id]},
    )
    episode = _thaw_hits(
      value["episode_candidates"],
      retriever=retriever,
      allowed={entry.source_id for entry in corpus.episode_entries.get(case.question_id, ())},
    )
    available = len(corpus.entries[case.question_id])
    expected_count = (
      0
      if retriever == "none"
      else available
      if candidates == 0 or retriever == "full"
      else min(candidates, available)
    )
    expected_episodes = (
      0
      if retriever == "none"
      else min(episodes, len(corpus.episode_entries.get(case.question_id, ())))
    )
    if len(primary) != expected_count or len(episode) != expected_episodes:
      raise LongMemError("ranking_candidate_count_mismatch")


def _ranking_text(config: dict[str, Any]) -> str:
  if config["source"] == "memories":
    return "memory text"
  if config["source"] == "chunks":
    return "role-preserving chunks"
  return "full turns" if config.get("dense_full_turns", False) else "user turns"


def _thaw_hits(
  values: Any,
  *,
  retriever: str,
  allowed: set[str],
) -> tuple[Hit, ...]:
  if not isinstance(values, list):
    raise LongMemError("ranking_candidates_invalid")
  hits = []
  for rank, value in enumerate(values, start=1):
    if not isinstance(value, dict) or set(value) != {"source_id", "route", "paths"}:
      raise LongMemError("ranking_candidate_shape_invalid")
    source_id = value["source_id"]
    route = value["route"]
    paths = value["paths"]
    if (
      not isinstance(source_id, str)
      or not source_id
      or source_id not in allowed
      or not isinstance(route, dict)
      or route != {"lane": retriever, "rank": rank, "signal": retriever}
      or not isinstance(paths, list)
    ):
      raise LongMemError("ranking_candidate_invalid")
    parsed = []
    for path in paths:
      if not isinstance(path, dict) or set(path) != {"lane", "rank", "signal", "relation"}:
        raise LongMemError("ranking_path_invalid")
      if (
        not isinstance(path["lane"], str)
        or not path["lane"].strip()
        or isinstance(path["rank"], bool)
        or not isinstance(path["rank"], int)
        or path["rank"] < 1
        or not isinstance(path["signal"], str)
        or not path["signal"].strip()
        or len(path["signal"]) > 512
        or (
          path["rank"] > _MAX_ROUTE_RANK
          and len(f'{path["signal"]}:frozen-rank={path["rank"]}') > 512
        )
        or (
          path["relation"] is not None
          and (
            not isinstance(path["relation"], str)
            or not path["relation"].strip()
            or len(path["relation"]) > 512
          )
        )
      ):
        raise LongMemError("ranking_path_invalid")
      parsed.append(RankedPath(**path))
    hits.append(Hit(source_id, tuple(parsed)))
  if len(hits) != len({hit.source_id for hit in hits}):
    raise LongMemError("ranking_candidate_identity_duplicated")
  return tuple(hits)


def _selection_identity(semantic: dict[str, Any]) -> dict[str, Any]:
  config = semantic["config"]
  return {
    **semantic,
    "config": {
      **config,
      "ranking": {"ranking_id": config["ranking"]["ranking_id"]},
    },
    "summary": _identity_summary(semantic["summary"]),
  }


def _source(args: argparse.Namespace) -> dict[str, Any]:
  if args.file is not None:
    if not args.sha256 or not args.revision:
      raise LongMemError("custom_dataset_identity_required")
    return {
      "repository": "custom",
      "revision": args.revision,
      "path": args.file,
      "sha256": args.sha256,
      "size": args.file.stat().st_size if args.file.exists() else -1,
    }
  name = args.dataset or "s"
  spec = _DATASETS[name]
  return {
    "repository": _DATASET_REPOSITORY,
    "revision": _DATASET_REVISION,
    "path": args.data / spec["file"],
    "sha256": spec["sha256"],
    "size": spec["size"],
  }


def _load_memories(
  args: argparse.Namespace,
  *,
  source: dict[str, Any],
  cases: tuple[Case, ...],
) -> tuple[memory.Artifact | None, dict[str, tuple[Memory, ...]]]:
  import memory

  if args.source != "memories":
    return None, {}
  try:
    artifact = memory.load(args.artifact, sha256=args.artifact_sha256)
  except memory.MemoryCompileError as exc:
    raise LongMemError(str(exc)) from exc
  if (
    artifact.benchmark_repository != _BENCHMARK_REPOSITORY
    or artifact.benchmark_revision != _BENCHMARK_REVISION
  ):
    raise LongMemError("memory_artifact_benchmark_mismatch")
  if (
    artifact.dataset_repository != source["repository"]
    or artifact.dataset_revision != source["revision"]
    or artifact.dataset_sha256 != source["sha256"]
    or artifact.dataset_size != source["size"]
  ):
    raise LongMemError("memory_artifact_dataset_mismatch")

  by_case = {case.question_id: case for case in cases}
  sessions_by_case = {
    case.question_id: {session.source_id: session for session in case.sessions}
    for case in cases
  }
  all_sources = {
    source_id
    for sessions in sessions_by_case.values()
    for source_id in sessions
  }
  grouped: dict[str, list[Memory]] = {}
  for record in artifact.records:
    case = by_case.get(record.case_id)
    if case is None:
      raise LongMemError("memory_artifact_case_missing")
    session = sessions_by_case[record.case_id].get(record.source.fragment)
    if session is None:
      reason = (
        "memory_artifact_source_scope_mismatch"
        if record.source.fragment in all_sources
        else "memory_artifact_source_missing"
      )
      raise LongMemError(reason)
    if record.source_date != session.date:
      raise LongMemError("memory_artifact_source_date_mismatch")
    grouped.setdefault(record.case_id, []).append(Memory(record=record, session=session))
  return artifact, {
    case_id: tuple(sorted(values, key=lambda value: value.record.record_id))
    for case_id, values in grouped.items()
  }


def _session_entries(case: Case, *, full_turns: bool = False) -> tuple[Entry, ...]:
  return tuple(
    Entry(
      source_id=session.source_id,
      benchmark_id=session.benchmark_id,
      text=session.content if full_turns else session.text,
      at=session.at,
      content=session.content,
      revision=session.date,
    )
    for session in case.sessions
  )


def _chunk_entries(case: Case, *, max_chars: int) -> tuple[Entry, ...]:
  return tuple(
    Entry(
      source_id=f"{session.source_id}#turn={turn_index},chunk={chunk_index}",
      benchmark_id=session.benchmark_id,
      text=content,
      at=session.at,
      content=content,
      revision=session.date,
    )
    for session in case.sessions
    for turn_index, turn in enumerate(session.turns)
    for chunk_index, content in enumerate(_turn_chunks(turn, max_chars=max_chars))
  )


def _turn_chunks(turn: Turn, *, max_chars: int) -> tuple[str, ...]:
  prefix = f"{turn.role}: "
  width = max_chars - len(prefix)
  chunks = []
  start = 0
  while start < len(turn.content):
    end = min(start + width, len(turn.content))
    if end < len(turn.content):
      boundary = turn.content.rfind(" ", start, end + 1)
      if boundary > start:
        end = boundary
    value = turn.content[start:end].strip()
    if value:
      chunks.append(f"{prefix}{value}")
    start = end
    while start < len(turn.content) and turn.content[start].isspace():
      start += 1
  return tuple(chunks)


def _episode_entries(case: Case, *, availability: str) -> tuple[Entry, ...]:
  available = _available_sessions(case, availability=availability)
  return tuple(
    Entry(
      source_id=session.source_id,
      benchmark_id=session.benchmark_id,
      text=session.text,
      at=session.at,
    )
    for session in available
  )


def _memory_entries(values: tuple[Memory, ...]) -> tuple[Entry, ...]:
  return tuple(
    Entry(
      source_id=value.record.record_id,
      benchmark_id=value.session.benchmark_id,
      text=value.record.text,
      at=value.session.at,
    )
    for value in values
  )


def _retrieve(case: Case, *, retriever: _Retriever, limit: int) -> tuple[Hit, ...]:
  return _retrieve_entries(
    case,
    _session_entries(case),
    retriever=retriever,
    limit=limit,
  )


def _retrieve_entries(
  case: Case,
  entries: tuple[Entry, ...],
  *,
  retriever: _Retriever,
  limit: int,
) -> tuple[Hit, ...]:
  if not entries or retriever == "none":
    return ()
  if retriever == "recent":
    ordered = sorted(enumerate(entries), key=lambda item: (-item[1].at.timestamp(), item[0]))
  elif retriever == "full":
    ordered = list(enumerate(entries))
    limit = len(entries)
  elif retriever == "lexical":
    bm25 = BM25Okapi([entry.text.split(" ") for entry in entries])
    scores = bm25.get_scores(case.question.split(" "))
    ordered = [(index, entries[index]) for index in scores.argsort()[::-1]]
  elif retriever == "oracle":
    answer = set(case.answer_session_ids)
    ordered = sorted(enumerate(entries), key=lambda item: (item[1].benchmark_id not in answer, item[0]))
  else:
    raise LongMemError("qdrant_dependency_missing:run_with_uv_script")
  return tuple(Hit(entry.source_id) for _, entry in ordered[:limit])


def _retrieve_episodes(
  case: Case,
  entries: tuple[Entry, ...],
  *,
  retriever: _Retriever,
  limit: int,
) -> tuple[Hit, ...]:
  if retriever == "full":
    return tuple(Hit(entry.source_id) for entry in entries[:limit])
  return _retrieve_entries(case, entries, retriever=retriever, limit=limit)


def _rrf(case: Case, *rankings: Ranking, limit: int) -> tuple[Hit, ...]:
  return _rrf_entries(_session_entries(case), *rankings, limit=limit)


def _rrf_entries(
  entries: tuple[Entry, ...],
  *rankings: Ranking,
  limit: int,
) -> tuple[Hit, ...]:
  scores: dict[str, float] = {}
  paths: dict[str, list[SelectionPath]] = {}
  for ranking in rankings:
    identities = tuple(hit.source_id for hit in ranking.hits)
    if len(identities) != len(set(identities)):
      raise LongMemError("rrf_ranking_identity_duplicated")
    for rank, hit in enumerate(ranking.hits, start=1):
      scores[hit.source_id] = scores.get(hit.source_id, 0.0) + 1 / (60 + rank)
      paths.setdefault(hit.source_id, []).append(
        RankedPath(lane=ranking.lane, rank=rank, signal="retrieved")
      )
  order = {entry.source_id: index for index, entry in enumerate(entries)}
  if not set(scores) <= set(order):
    raise LongMemError("rrf_result_scope_mismatch")
  source_ids = sorted(scores, key=lambda source_id: (-scores[source_id], order[source_id]))
  return tuple(Hit(source_id, tuple(paths[source_id])) for source_id in source_ids[:limit])


def _ranking_partition(base: str, *, rank: int, total: int) -> str:
  pages = max(1, math.ceil(total / _MAX_ROUTE_RANK))
  if pages == 1:
    return base
  return f"{base}:frozen-page:{(rank - 1) // _MAX_ROUTE_RANK}"


def _ranking_priorities(base: str, *, total: int) -> tuple[SelectionPriority, ...]:
  pages = max(1, math.ceil(total / _MAX_ROUTE_RANK))
  if pages == 1:
    return (SelectionPriority(label=base, score=0),)
  return tuple(
    SelectionPriority(
      label=f"{base}:frozen-page:{page}",
      score=(pages - page - 1) * _MAX_ROUTE_RANK,
    )
    for page in range(pages)
  )


def _kernel_rank(rank: int) -> int:
  return (rank - 1) % _MAX_ROUTE_RANK + 1


def _kernel_signal(signal: str, *, rank: int, total: int) -> str:
  return signal if total <= _MAX_ROUTE_RANK else f"{signal}:frozen-rank={rank}"


def _kernel_paths(paths: tuple[RankedPath, ...]) -> tuple[SelectionPath, ...]:
  return tuple(
    SelectionPath(
      lane=path.lane,
      rank=_kernel_rank(path.rank),
      signal=(
        path.signal
        if path.rank <= _MAX_ROUTE_RANK
        else f"{path.signal}:frozen-rank={path.rank}"
      ),
      relation=path.relation,
    )
    for path in paths
  )


def _govern(
  case: Case,
  hits: tuple[Hit, ...],
  *,
  entries: tuple[Entry, ...] | None = None,
  retriever: _Retriever,
  top_k: int,
  chars: int,
  lexical_weight: int,
) -> dict[str, Any]:
  entries = entries or _session_entries(case)
  by_id = {entry.source_id: entry for entry in entries}
  if any(hit.source_id not in by_id for hit in hits):
    raise LongMemError("retrieval_result_scope_mismatch")
  items = tuple(
    _entry_item(
      by_id[hit.source_id],
      partition=_ranking_partition("history", rank=rank, total=len(hits)),
      paths=_kernel_paths(hit.paths),
    )
    for rank, hit in enumerate(hits, start=1)
  )
  routes = tuple(
    SelectionRoute(
      source="session",
      source_id=hit.source_id,
      lane=retriever,
      rank=_kernel_rank(rank),
      signal=_kernel_signal(retriever, rank=rank, total=len(hits)),
    )
    for rank, hit in enumerate(hits, start=1)
  )
  selection = select(
    items,
    routes=routes,
    query=case.question,
    limits=SelectionLimits(max_items=top_k, max_chars=chars),
    policy=SelectionPolicy(
      partitions=_ranking_priorities("history", total=len(hits)),
      kinds=(SelectionPriority(label="session", score=0),),
      source_order=("session",),
      route_order=(retriever,),
      lexical_weight=lexical_weight,
      confidence_weight=0,
      route_rank_ceiling=_MAX_ROUTE_RANK,
    ),
    now=case.asked_at,
    include_paths=True,
  )
  outcomes = tuple(_outcome(outcome) for outcome in selection.outcomes)
  selected = tuple(
    outcome.candidate.source_id
    for outcome in sorted(selection.selected, key=lambda item: item.rank)
  )
  return {
    "selected_occurrence_ids": selected,
    "content": selection.content,
    "receipt": {
      "content_chars": len(selection.content),
      "content_sha256": hashlib.sha256(selection.content.encode()).hexdigest(),
      "source_count": selection.source_count,
      "included_count": selection.included_count,
      "truncated": selection.truncated,
      "outcomes": outcomes,
    },
  }


def _session_item(
  session: Session,
  *,
  partition: str = "history",
  paths: tuple[SelectionPath, ...] = (),
) -> SelectionItem:
  return _entry_item(
    Entry(
      source_id=session.source_id,
      benchmark_id=session.benchmark_id,
      text=session.text,
      at=session.at,
      content=session.content,
      revision=session.date,
    ),
    partition=partition,
    paths=paths,
  )


def _entry_item(
  entry: Entry,
  *,
  partition: str = "history",
  paths: tuple[SelectionPath, ...] = (),
) -> SelectionItem:
  return SelectionItem(
    source="session",
    source_id=entry.source_id,
    partition=partition,
    kind="session",
    text=entry.text,
    content=(
      f"Session Date: {entry.revision}\nSession Content:\n{entry.content}"
      if entry.content
      else ""
    ),
    updated_at=entry.at,
    revision=entry.revision,
    source_digest=source_digest(entry.content),
    paths=paths,
  )


def _govern_memory(
  case: Case,
  values: tuple[Memory, ...],
  hits: tuple[Hit, ...],
  *,
  episode_hits: tuple[Hit, ...] = (),
  artifact: memory.Artifact,
  source: dict[str, Any],
  retriever: _Retriever,
  top_k: int,
  chars: int,
  lexical_weight: int,
) -> dict[str, Any]:
  if any(value.record.case_id != case.question_id for value in values):
    raise LongMemError("memory_record_scope_mismatch")
  by_id = {value.record.record_id: value for value in values}
  if any(hit.source_id not in by_id for hit in hits):
    raise LongMemError("retrieval_result_scope_mismatch")
  source_backed = artifact.schema == "agos-memory-lab-memory-v2"
  selection_hits, evidence_values = (
    _evidence_groups(by_id, hits) if source_backed else (hits, ())
  )
  ranks = {hit.source_id: rank for rank, hit in enumerate(hits, start=1)}
  available = _available_sessions(case, availability=artifact.availability)
  sessions = {session.source_id: session for session in available}
  now = max((session.at for session in available), default=case.asked_at)
  now = max(now, case.asked_at)
  if any(hit.source_id not in sessions for hit in episode_hits):
    raise LongMemError("episode_retrieval_result_scope_mismatch")
  retained = {}
  reopened = {}
  policy = RetentionPolicy()
  for rank, hit in enumerate(hits, start=1):
    value = by_id[hit.source_id]
    decision = retain(
      RetentionState(
        updated_at=value.session.at,
        expires_at=value.record.expires_at,
      ),
      policy=policy,
      now=now,
    )
    retained[hit.source_id] = decision
    reopened[hit.source_id] = _reopen(case, value, source=source)
  items = [
      SelectionItem(
        source="memory",
        source_id=value.record.record_id,
        partition=_ranking_partition("case", rank=rank, total=len(hits)),
        kind=value.record.kind,
        text=value.record.text,
        content=_memory_content(value) if source_backed else value.record.text,
        confidence=value.record.confidence,
        updated_at=value.session.at,
        revision=artifact.artifact_id,
        source_digest=value.record.source.digest,
        omission="retention" if isinstance(decision, Omit) else None,
        paths=_kernel_paths(hit.paths),
      )
    for hit in selection_hits
    for rank in (ranks[hit.source_id],)
    for value in (by_id[hit.source_id],)
    for decision in (retained[hit.source_id],)
    if reopened[hit.source_id]["decision"] == "current"
  ]
  items.extend(
    _session_item(sessions[hit.source_id], paths=_kernel_paths(hit.paths))
    for hit in episode_hits
  )
  routes = tuple(
    SelectionRoute(
      source="memory",
      source_id=hit.source_id,
      lane=retriever,
      rank=_kernel_rank(rank),
      signal=_kernel_signal(retriever, rank=rank, total=len(hits)),
    )
    for hit in selection_hits
    if reopened[hit.source_id]["decision"] == "current"
    for rank in (ranks[hit.source_id],)
  ) + tuple(
    SelectionRoute(
      source="session",
      source_id=hit.source_id,
      lane=retriever,
      rank=rank,
      signal=retriever,
    )
    for rank, hit in enumerate(episode_hits, start=1)
  )
  mixed = bool(episode_hits)
  selection = select(
    tuple(items),
    routes=routes,
    query=case.question,
    limits=SelectionLimits(max_items=top_k, max_chars=chars),
    policy=SelectionPolicy(
      partitions=_ranking_priorities("case", total=len(hits))
      + ((SelectionPriority(label="history", score=0),) if mixed else ()),
      kinds=tuple(
        SelectionPriority(label=kind, score=0)
        for kind in sorted({item.kind for item in items})
      ),
      source_order=("memory", "session") if mixed else ("memory",),
      route_order=(retriever,),
      lexical_weight=lexical_weight,
      confidence_weight=0,
      route_rank_ceiling=_MAX_ROUTE_RANK,
    ),
    now=now,
    include_paths=True,
  )
  content, partial_evidence = _omit_partial_evidence(
    selection.content,
    selection.selected,
    content_by_id={item.source_id: item.content for item in items if item.source == "memory"},
    enabled=source_backed,
  )
  outcomes = tuple(
    _outcome(outcome, exact=mixed or source_backed, omitted=partial_evidence)
    for outcome in selection.outcomes
  )
  selected_memory = tuple(
    outcome.candidate.source_id
    for outcome in sorted(selection.selected, key=lambda item: item.rank)
    if outcome.candidate.source == "memory"
    and outcome.candidate.source_id not in partial_evidence
  )
  selected_episodes = tuple(
    outcome.candidate.source_id
    for outcome in sorted(selection.selected, key=lambda item: item.rank)
    if outcome.candidate.source == "session"
  )
  if any(reopened[record_id]["decision"] != "current" for record_id in selected_memory):
    raise LongMemError("memory_selected_support_invalid")
  receipt = {
    "content_chars": len(content),
    "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
    "source_count": selection.source_count,
    "included_count": selection.included_count - len(partial_evidence),
    "truncated": selection.truncated,
    "retention": tuple(
      {
        "record_id": hit.source_id,
        "decision": "omit" if isinstance(retained[hit.source_id], Omit) else "retain",
        **(
          {"reason": retained[hit.source_id].reason}
          if isinstance(retained[hit.source_id], Omit)
          else {}
        ),
      }
      for hit in hits
    ),
    "support": tuple(reopened[hit.source_id] for hit in hits),
    "outcomes": outcomes,
  }
  if source_backed:
    selected_evidence = {
      by_id[record_id].record.evidence_id for record_id in selected_memory
    }
    receipt = {
      **receipt,
      "ranked_record_count": len(hits),
      "distinct_evidence_value_count": len(evidence_values),
      "duplicate_records_collapsed": len(hits) - len(evidence_values),
      "evidence_values": tuple(
        {**value, "selected": value["evidence_id"] in selected_evidence}
        for value in evidence_values
      ),
      "selected_evidence_ids": tuple(
        by_id[record_id].record.evidence_id for record_id in selected_memory
      ),
      "distinct_source_sessions_selected": len(
        {by_id[record_id].session.source_id for record_id in selected_memory}
      ),
    }
  return {
    "selected_memory_ids": selected_memory,
    "selected_episode_occurrence_ids": selected_episodes,
    "content": content,
    "receipt": receipt,
  }


def _evidence_groups(
  by_id: dict[str, Memory],
  hits: tuple[Hit, ...],
) -> tuple[tuple[Hit, ...], tuple[dict[str, Any], ...]]:
  grouped: dict[str, list[tuple[int, Hit]]] = {}
  order = []
  for rank, hit in enumerate(hits, start=1):
    evidence_id = by_id[hit.source_id].record.evidence_id
    if evidence_id is None:
      raise LongMemError("memory_evidence_identity_missing")
    if evidence_id not in grouped:
      grouped[evidence_id] = []
      order.append(evidence_id)
    grouped[evidence_id].append((rank, hit))
  representatives = tuple(grouped[evidence_id][0][1] for evidence_id in order)
  values = tuple(
    {
      "evidence_id": evidence_id,
      "representative_memory_id": grouped[evidence_id][0][1].source_id,
      "contributing_memory_ids": tuple(hit.source_id for _, hit in grouped[evidence_id]),
      "retrieval_routes": tuple(
        {
          "memory_id": hit.source_id,
          "rank": rank,
          "paths": _paths(hit.paths),
        }
        for rank, hit in grouped[evidence_id]
      ),
    }
    for evidence_id in order
  )
  return representatives, values


def _omit_partial_evidence(
  content: str,
  selected: tuple[Selected, ...],
  *,
  content_by_id: dict[str, str],
  enabled: bool,
) -> tuple[str, frozenset[str]]:
  if not enabled:
    return content, frozenset()
  partial = tuple(
    outcome
    for outcome in selected
    if outcome.candidate.source == "memory"
    and outcome.content_chars < len(content_by_id[outcome.candidate.source_id])
  )
  if not partial:
    return content, frozenset()
  if len(partial) != 1 or partial[0] != selected[-1]:
    raise LongMemError("memory_evidence_truncation_invalid")
  fitted_chars = partial[0].content_chars
  prefix = content[:-fitted_chars]
  if prefix.endswith("\n"):
    prefix = prefix[:-1]
  return prefix, frozenset((partial[0].candidate.source_id,))


def _memory_content(value: Memory) -> str:
  quotes = _evidence_quotes(value)
  evidence = "\n".join(f"{role.title()}: {quote}" for role, quote in quotes)
  return (
    f"Memory topic: {value.record.text}\n"
    f"Source date: {value.record.source_date}\n"
    f"Source evidence:\n{evidence}"
  )


def _evidence_quotes(value: Memory) -> tuple[tuple[str, str], ...]:
  if value.record.evidence_id is None or not value.record.evidence:
    raise LongMemError("memory_evidence_missing")
  quotes = []
  for span in value.record.evidence:
    if span.turn_index >= len(value.session.turns):
      raise LongMemError("memory_evidence_turn_missing")
    turn = value.session.turns[span.turn_index]
    if span.role != turn.role:
      raise LongMemError("memory_evidence_role_mismatch")
    if span.start < 0 or span.end > len(turn.content) or span.end <= span.start:
      raise LongMemError("memory_evidence_span_invalid")
    quote = turn.content[span.start : span.end]
    if hashlib.sha256(quote.encode()).hexdigest() != span.text_sha256:
      raise LongMemError("memory_evidence_text_mismatch")
    quotes.append((span.role, quote))
  return tuple(quotes)


def _available_sessions(case: Case, *, availability: str) -> tuple[Session, ...]:
  if availability == "released":
    return case.sessions
  if availability == "causal":
    return tuple(session for session in case.sessions if session.at <= case.asked_at)
  raise LongMemError("memory_availability_invalid")


def _reopen(
  case: Case,
  value: Memory,
  *,
  source: dict[str, Any],
) -> dict[str, str]:
  if value.record.case_id != case.question_id:
    raise LongMemError("memory_record_reopen_scope_mismatch")
  current = ReopenedSource(
    owner=f"{source['repository']}#{case.question_id}",
    revision=source["revision"],
    fragment=value.session.source_id,
    kind="session",
    digest=source_digest(value.session.content),
    current_revision=source["revision"],
  )
  decision = support(value.record.source, current)
  reopened = {
    "record_id": value.record.record_id,
    "source_ref": value.record.source_ref,
    "source_occurrence_id": value.session.source_id,
    "source_digest": value.record.source.digest,
    "reopened_digest": current.digest,
    "decision": type(decision).__name__.lower(),
  }
  if reopened["decision"] == "current" and value.record.evidence_id is not None:
    try:
      _evidence_quotes(value)
    except LongMemError as exc:
      return {**reopened, "decision": "invalid", "reason": str(exc)}
  return reopened


def _outcome(
  outcome: Selected | Omitted,
  *,
  exact: bool = False,
  omitted: frozenset[str] = frozenset(),
) -> dict[str, Any]:
  candidate = outcome.candidate
  value = {
    "source_id": candidate.source_id,
    "candidate_rank": candidate.candidate_rank,
    "score": candidate.score,
    "text_hash": candidate.text_hash,
    "paths": _paths(candidate.paths),
  }
  if exact:
    value = {
      **value,
      "source": candidate.source,
      "revision": candidate.revision,
      "source_digest": candidate.source_digest,
    }
  if candidate.source_id in omitted:
    return {**value, "selected": False, "reason": "char_budget"}
  if isinstance(outcome, Selected):
    return {**value, "selected": True, "rank": outcome.rank, "content_chars": outcome.content_chars}
  return {**value, "selected": False, "reason": outcome.reason}


def _paths(paths: tuple[SelectionPath, ...]) -> tuple[dict[str, Any], ...]:
  return tuple(
    {
      "lane": path.lane,
      "rank": path.rank,
      "signal": path.signal,
      "relation": path.relation,
    }
    for path in paths
  )


def _metrics(ranked: tuple[str, ...], correct: tuple[str, ...]) -> dict[str, float] | None:
  if not correct:
    return None
  gold = set(correct)
  metrics: dict[str, float] = {}
  for cut in _CUTS:
    recalled = set(ranked[:cut])
    relevances = tuple(1 if source_id in gold else 0 for source_id in ranked[:cut])
    ideal = (1,) * min(len(gold), cut)
    metrics[f"recall_any@{cut}"] = float(bool(recalled & gold))
    metrics[f"recall_all@{cut}"] = float(gold <= recalled)
    metrics[f"ndcg_any@{cut}"] = round(_dcg(relevances) / _dcg(ideal), 8) if ideal else 0.0
  return metrics


def _dcg(relevances: tuple[int, ...]) -> float:
  if not relevances:
    return 0.0
  return float(relevances[0]) + sum(value / math.log2(index + 1) for index, value in enumerate(relevances[1:], start=1))


def _summary(results: list[dict[str, Any]]) -> dict[str, Any]:
  eligible = [result for result in results if not result["abstention"] and result["answer_session_ids"]]
  by_type: dict[str, list[dict[str, Any]]] = {}
  for result in eligible:
    by_type.setdefault(result["question_type"], []).append(result)
  return {
    "cases": len(results),
    "eligible": len(eligible),
    "ignored_abstention": sum(result["abstention"] for result in results),
    "ignored_missing_target": sum(not result["abstention"] and not result["answer_session_ids"] for result in results),
    "retrieval": _average(eligible, stage="retrieval"),
    "kernel": _average(eligible, stage="kernel"),
    "selection": _selection_summary(results),
    "by_type": {
      question_type: {
        "cases": len(group),
        "retrieval": _average(group, stage="retrieval"),
        "kernel": _average(group, stage="kernel"),
      }
      for question_type, group in sorted(by_type.items())
    },
  }


def _average(results: list[dict[str, Any]], *, stage: str) -> dict[str, float]:
  if not results:
    return {}
  names = results[0]["metrics"][stage]
  if names is None:
    return {}
  return {
    name: round(fmean(result["metrics"][stage][name] for result in results), 8)
    for name in names
  }


def _selection_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
  reasons: dict[str, int] = {}
  for result in results:
    for outcome in result["kernel"]["outcomes"]:
      reason = "selected" if outcome["selected"] else outcome["reason"]
      reasons[reason] = reasons.get(reason, 0) + 1
  return {
    "truncated_cases": sum(result["kernel"]["truncated"] for result in results),
    "depth_omissions": sum(len(result.get("depth_omissions", ())) for result in results),
    "mean_candidates": round(fmean(result["kernel"]["source_count"] for result in results), 8),
    "mean_selected": round(fmean(result["kernel"]["included_count"] for result in results), 8),
    "mean_selected_items": round(fmean(_selected_item_count(result) for result in results), 8),
    "mean_distinct_sessions": round(
      fmean(len(set(result["selected_session_ids"])) for result in results),
      8,
    ),
    "mean_content_chars": round(fmean(result["kernel"]["content_chars"] for result in results), 8),
    "outcomes": dict(sorted(reasons.items())),
  }


def _selected_item_count(result: dict[str, Any]) -> int:
  selected = result.get(
    "selected_memory_ids",
    result.get("selected_chunk_ids", result.get("selected_occurrence_ids", ())),
  )
  return len(selected) + len(result.get("selected_episode_occurrence_ids", ()))


def _identity_summary(summary: dict[str, Any]) -> dict[str, Any]:
  selection = {
    key: value
    for key, value in summary["selection"].items()
    if key not in {"mean_selected_items", "mean_distinct_sessions"}
  }
  return {**summary, "selection": selection}


class _Qdrant:
  def __init__(
    self,
    cases: tuple[Case, ...],
    entries_by_case: dict[str, tuple[Entry, ...]],
    *,
    hybrid: bool,
    model: str,
    cache: Path,
    text: str,
    batch_size: int,
    embedder: Any | None = None,
  ) -> None:
    try:
      from fastembed import TextEmbedding
      from qdrant_client import QdrantClient, models
    except ImportError as exc:
      raise LongMemError("qdrant_dependency_missing:run_with_uv_script") from exc

    cache.mkdir(parents=True, exist_ok=True)
    self._models = models
    self._client = QdrantClient(":memory:")
    self.embedder = embedder if embedder is not None else TextEmbedding(model, cache_dir=str(cache))
    self._hybrid = hybrid
    self._collection = "longmem"
    self.identity = {
      "qdrant_client": version("qdrant-client"),
      "fastembed": version("fastembed"),
      "runtime": {
        "numpy": version("numpy"),
        "onnxruntime": version("onnxruntime"),
        "tokenizers": version("tokenizers"),
      },
      "dense": _model_identity(self.embedder),
      "index_batch_size": batch_size,
      "fusion": (
        {
          "algorithm": "rrf",
          "k": 60,
          "lexical": _retriever_identity(
            "lexical",
            text="user turns" if text == "full turns" else text,
          ),
        }
        if hybrid
        else None
      ),
      **({"text": text} if text != "user turns" else {}),
    }

    rows = tuple(
      (case.question_id, entry)
      for case in cases
      for entry in entries_by_case[case.question_id]
    )
    self._client.create_collection(
      self._collection,
      vectors_config={
        "dense": models.VectorParams(size=self.embedder.embedding_size, distance=models.Distance.COSINE)
      },
    )
    for start in range(0, len(rows), batch_size):
      batch = rows[start : start + batch_size]
      dense_vectors = self.embedder.embed(
        (entry.text for _, entry in batch),
        batch_size=batch_size,
      )
      points = [
        models.PointStruct(
          id=start + offset,
          payload={"question_id": question_id, "source_id": entry.source_id},
          vector={"dense": vector.tolist()},
        )
        for offset, ((question_id, entry), vector) in enumerate(
          zip(batch, dense_vectors, strict=True)
        )
      ]
      self._client.upsert(self._collection, points=points, wait=True)

  def retrieve(
    self,
    case: Case,
    entries: tuple[Entry, ...],
    *,
    limit: int,
  ) -> tuple[Hit, ...]:
    if not entries:
      return ()
    models = self._models
    dense = next(iter(self.embedder.query_embed(case.question))).tolist()
    query_filter = models.Filter(
      must=[models.FieldCondition(key="question_id", match=models.MatchValue(value=case.question_id))]
    )
    response = self._client.query_points(
      self._collection,
      query=dense,
      using="dense",
      query_filter=query_filter,
      limit=limit,
      with_payload=["question_id", "source_id"],
    )
    allowed = {entry.source_id for entry in entries}
    payloads = tuple(point.payload or {} for point in response.points)
    if any(
      payload.get("question_id") != case.question_id or payload.get("source_id") not in allowed
      for payload in payloads
    ):
      raise LongMemError("qdrant_result_scope_mismatch")
    hits = tuple(Hit(str(payload["source_id"])) for payload in payloads)
    if len(hits) != len(set(hit.source_id for hit in hits)):
      raise LongMemError("qdrant_result_identity_duplicated")
    if not self._hybrid:
      return hits
    lexical = _retrieve_entries(case, entries, retriever="lexical", limit=limit)
    return _rrf_entries(
      entries,
      Ranking("qdrant-dense", hits),
      Ranking("lexical", lexical),
      limit=limit,
    )

  def close(self) -> None:
    self._client.close()


def _load(path: Path) -> tuple[Case, ...]:
  try:
    with path.open(encoding="utf-8") as source:
      values = json.load(source)
  except (OSError, json.JSONDecodeError) as exc:
    raise LongMemError(f"dataset_read_failed:{exc}") from exc
  if not isinstance(values, list):
    raise LongMemError("dataset_root_invalid")
  cases = tuple(_case(value) for value in values)
  ids = tuple(case.question_id for case in cases)
  if len(ids) != len(set(ids)):
    raise LongMemError("dataset_question_identity_duplicated")
  return cases


def _select_cases(
  cases: tuple[Case, ...],
  *,
  args: argparse.Namespace,
  source: dict[str, Any],
) -> tuple[tuple[Case, ...], dict[str, Any] | None]:
  if args.offset < 0 or args.limit < 0:
    raise LongMemError("dataset_window_invalid")
  identity = None
  manifest_path = getattr(args, "manifest", None)
  if manifest_path is not None:
    try:
      cases, manifest = case_manifest.select(
        manifest_path,
        cases,
        benchmark={"repository": _BENCHMARK_REPOSITORY, "revision": _BENCHMARK_REVISION},
        dataset=source,
      )
    except case_manifest.ManifestError as exc:
      raise LongMemError(str(exc)) from exc
    identity = {"mode": "manifest", "manifest": manifest}
  selected = cases[args.offset : None if args.limit == 0 else args.offset + args.limit]
  if not selected:
    raise LongMemError("dataset_selection_empty")
  return selected, identity


def _case(value: Any) -> Case:
  if not isinstance(value, dict):
    raise LongMemError("dataset_case_invalid")
  question_id = _text(value.get("question_id"), "dataset_question_id_invalid")
  question_type = _text(value.get("question_type"), "dataset_question_type_invalid")
  question = _text(value.get("question"), "dataset_question_invalid")
  question_date = _text(value.get("question_date"), "dataset_question_date_invalid")
  session_ids = _texts(value.get("haystack_session_ids"), "dataset_session_ids_invalid")
  dates = _texts(value.get("haystack_dates"), "dataset_session_dates_invalid")
  sessions = value.get("haystack_sessions")
  if not isinstance(sessions, list) or len(session_ids) != len(dates) or len(session_ids) != len(sessions):
    raise LongMemError("dataset_session_shape_invalid")
  rows = tuple(
    _session(index=index, benchmark_id=source_id, date=date, turns=turns)
    for index, (source_id, date, turns) in enumerate(zip(session_ids, dates, sessions, strict=True))
  )
  answers = _texts(value.get("answer_session_ids"), "dataset_answer_session_ids_invalid")
  if not set(answers) <= set(session_ids):
    raise LongMemError("dataset_answer_session_missing")
  return Case(
    question_id=question_id,
    question_type=question_type,
    question=question,
    question_date=question_date,
    asked_at=_date(question_date),
    sessions=rows,
    answer_session_ids=answers,
  )


def _session(*, index: int, benchmark_id: str, date: str, turns: Any) -> Session:
  text, content, parsed = _session_text(turns)
  return Session(
    source_id=f"{index}:{benchmark_id}",
    benchmark_id=benchmark_id,
    date=date,
    at=_date(date),
    text=text,
    content=content,
    turns=parsed,
  )


def _session_text(value: Any) -> tuple[str, str, tuple[Turn, ...]]:
  if not isinstance(value, list):
    raise LongMemError("dataset_session_invalid")
  user: list[str] = []
  dialogue: list[str] = []
  turns: list[Turn] = []
  for turn in value:
    if not isinstance(turn, dict) or turn.get("role") not in {"user", "assistant"}:
      raise LongMemError("dataset_turn_invalid")
    content = turn.get("content")
    if not isinstance(content, str):
      raise LongMemError("dataset_turn_content_invalid")
    dialogue.append(f"{turn['role']}: {content}")
    turns.append(Turn(role=turn["role"], content=content))
    if turn["role"] == "user":
      user.append(content)
  return " ".join(user), "\n".join(dialogue), tuple(turns)


def _date(value: str) -> datetime:
  try:
    return datetime.strptime(f"{value[:10]} {value[-5:]}", "%Y/%m/%d %H:%M").replace(tzinfo=timezone.utc)
  except ValueError as exc:
    raise LongMemError("dataset_date_invalid") from exc


def _text(value: Any, error: str) -> str:
  if not isinstance(value, str) or not value.strip():
    raise LongMemError(error)
  return value


def _texts(value: Any, error: str) -> tuple[str, ...]:
  if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
    raise LongMemError(error)
  return tuple(value)


def _verify_file(path: Path, *, sha256: str, size: int) -> None:
  if not path.is_file():
    raise LongMemError(f"dataset_missing:{path}")
  if path.stat().st_size != size:
    raise LongMemError("dataset_size_mismatch")
  digest = hashlib.sha256()
  with path.open("rb") as source:
    while chunk := source.read(1024 * 1024):
      digest.update(chunk)
  if digest.hexdigest() != sha256:
    raise LongMemError("dataset_sha256_mismatch")


def _validate_rank(args: argparse.Namespace) -> None:
  _validate_corpus(args)
  if args.dense_full_turns and (not args.retriever.startswith("qdrant-") or args.source != "sessions"):
    raise LongMemError("dense_full_turns_requires_qdrant_sessions")
  if args.dense_batch is not None:
    if not args.retriever.startswith("qdrant-"):
      raise LongMemError("dense_batch_requires_qdrant")
    if args.dense_batch < 1 or args.dense_batch > _MAX_DENSE_BATCH:
      raise LongMemError("dense_batch_invalid")
  if args.episodes < 0:
    raise LongMemError("episode_candidate_limit_invalid")
  if args.episodes and args.source != "memories":
    raise LongMemError("episode_candidates_require_memories")
  if args.candidates < 0:
    raise LongMemError("candidate_limit_invalid")


def _validate_select(args: argparse.Namespace) -> None:
  _validate_corpus(args)
  if not _sha256(args.ranking_sha256):
    raise LongMemError("ranking_sha256_invalid")
  if args.depth < 1:
    raise LongMemError("depth_invalid")
  if args.chars < 1:
    raise LongMemError("char_limit_invalid")
  if args.lexical_weight < 0:
    raise LongMemError("lexical_weight_invalid")
  outputs = {args.out.resolve()}
  if args.contexts is not None:
    outputs.add(args.contexts.resolve())
  if len(outputs) != 1 + int(args.contexts is not None) or args.ranking.resolve() in outputs:
    raise LongMemError("selection_output_collision")


def _validate_corpus(args: argparse.Namespace) -> None:
  if args.source == "chunks":
    if args.chunk_chars is None:
      raise LongMemError("chunk_chars_required")
    if args.chunk_chars <= len("assistant: "):
      raise LongMemError("chunk_chars_invalid")
  elif args.chunk_chars is not None:
    raise LongMemError("chunk_chars_requires_chunks")
  if args.source == "memories":
    if args.artifact is None or not args.artifact_sha256:
      raise LongMemError("memory_artifact_identity_required")
  elif args.artifact is not None or args.artifact_sha256 is not None:
    raise LongMemError("memory_artifact_requires_memory_source")
  for value, error in (
    (args.offset, "offset_invalid"),
    (args.limit, "limit_invalid"),
  ):
    if value < 0:
      raise LongMemError(error)


def _benchmark_id(case: Case, source_id: str) -> str:
  for session in case.sessions:
    if session.source_id == source_id:
      return session.benchmark_id
  raise LongMemError("selected_occurrence_missing")


def _unique(values: tuple[str, ...]) -> tuple[str, ...]:
  return tuple(dict.fromkeys(values))


def _write(path: Path, value: dict[str, Any]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  partial = path.with_suffix(f"{path.suffix}.part")
  partial.write_bytes((json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8"))
  os.replace(partial, path)


def _write_jsonl(path: Path, values: list[dict[str, Any]]) -> str:
  path.parent.mkdir(parents=True, exist_ok=True)
  partial = path.with_suffix(f"{path.suffix}.part")
  encoded = "".join(f"{json.dumps(value, sort_keys=True)}\n" for value in values).encode("utf-8")
  partial.write_bytes(encoded)
  os.replace(partial, path)
  return hashlib.sha256(encoded).hexdigest()


def _digest(value: Any) -> str:
  return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def _file_digest(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as source:
    while chunk := source.read(1024 * 1024):
      digest.update(chunk)
  return digest.hexdigest()


def _sha256(value: Any) -> bool:
  if not isinstance(value, str) or len(value) != 64:
    return False
  try:
    bytes.fromhex(value)
  except ValueError:
    return False
  return True


def _invalid_constant(value: str) -> None:
  raise ValueError(value)


def _retriever_identity(retriever: _Retriever, *, text: str = "user turns") -> dict[str, Any]:
  if retriever == "lexical":
    return {
      "package": "rank-bm25",
      "version": version("rank-bm25"),
      "numpy": version("numpy"),
      "algorithm": "BM25Okapi",
      "text": text,
      "tie_order": "official descending argsort",
    }
  return {"algorithm": retriever}


def _model_identity(embedder: Any) -> dict[str, str]:
  value = getattr(embedder.model, "_model_dir", None)
  if not isinstance(value, (str, os.PathLike)):
    raise LongMemError("embedding_model_identity_missing")
  model_dir = Path(value)
  if not model_dir.is_dir():
    raise LongMemError("embedding_model_identity_missing")
  digest = hashlib.sha256()
  for path in sorted(path for path in model_dir.rglob("*") if path.is_file()):
    digest.update(str(path.relative_to(model_dir)).encode())
    digest.update(b"\0")
    with path.open("rb") as source:
      while chunk := source.read(1024 * 1024):
        digest.update(chunk)
  return {"name": embedder.model_name, "revision": model_dir.name, "sha256": digest.hexdigest()}


if __name__ == "__main__":
  main()
