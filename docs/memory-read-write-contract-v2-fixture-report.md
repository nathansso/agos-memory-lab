# Memory Read/Write Contract v2: Zero-Call Fixture Report

Date: 2026-08-23

No networked model calls or paid calls were made. All v2 evidence came from the
checked-in synthetic LongMemEval-shaped fixture.

## Contract results

- Structured extraction: v2 drafts retain normalized compact text, exact quote
  bytes, kind, and optional state key; request and resume identity bind the new
  output schema.
- Evidence compilation: exact single- and multi-turn quotes compile to stable
  offsets, roles, and hashes. Wrong turns, modified quotes, ambiguous quotes,
  and duplicate spans reject with counted reasons.
- Determinism: two v2 compilations from identical dataset and extractor bytes
  produce byte-identical artifacts.
- Loading: v1 dispatch remains explicit; v2 artifacts reload only after receipt,
  artifact, record, evidence, summary, and span-shape validation. A resigned
  artifact containing a zero-length span fails closed.
- State: additive records and different exact state keys coexist. A newer
  accepted value replaces the prior exact state; an evidence-invalid update
  leaves the accepted replacement active.
- Reader: retrieval entries contain compact text, while rendered context contains
  source date, source role, and exact quote. Two compact records sharing one
  evidence identity consume one reader value and retain both record IDs and
  original ranks in the receipt.
- Budget safety: a v2 evidence value that only partially fits is omitted instead
  of exposing a paraphrase or partial quote.

The state fixture compiled six proposals as four accepts, one admission
replacement, and one evidence rejection. It retained four active records and
five historical records, with two exact-key collisions and one rejected update.

## Local gates

```text
ruff check .                       PASS
python smoke.py                    PASS
pytest                             163 passed
```

The contract branch is rebased onto PR #44 head `2908c356`. Evidence projection
and duplicate collapse occur after its frozen retrieval-depth truncation, and
each representative retains its original frozen rank. The selection kernel,
dense retriever, and frozen paid artifacts remain unchanged.

The full paid 30-case artifact was not regenerated. The next authorized step is
the separately proposed six-case extraction validation.
