# Memory Read/Write Contract v2

## Invariant

Retrieval text may be compressed. Reader evidence may not be invented,
normalized, or reconstructed.

```text
structured draft
  -> exact source validation
  -> canonical spans + evidence identity
  -> admission + exact-key replacement
  -> retrieval over compact text
  -> reader projection from reopened spans
```

## Extractor value

New extraction commands emit `agos-memory-lab-extractor-v2` with revision
`longmem-source-backed-v1`:

```json
{
  "text": "The user prefers a 1:16 coffee-to-water ratio.",
  "kind": "preference",
  "evidence": [
    {
      "turn_index": 4,
      "quote": "I normally brew coffee at a 1:16 ratio."
    }
  ],
  "state_key": "user.preference.coffee_ratio"
}
```

`turn_index` is zero-based. Each draft has one to four quotes. Quotes are
verbatim decoded turn content; leading, trailing, and repeated whitespace is
significant. `state_key=null` means additive memory.

The extractor never emits confidence, expiry, record IDs, or supersession IDs.
The host fixes confidence at `1.0`, expiry at `null`, and owns all identities.

## Canonical evidence

For each quote, the compiler requires exactly one occurrence in the specified
turn and writes Unicode code-point offsets:

```json
{
  "turn_index": 4,
  "start": 18,
  "end": 66,
  "text_sha256": "...",
  "role": "user"
}
```

The compiler obtains `role` from the source. `end` is exclusive. The evidence
identity hashes the canonical source reference and ordered spans. Missing
turns, missing quotes, ambiguous quotes, and duplicate spans reject only the
draft and remain visible in the compilation receipt.

The artifact loader validates schema, bounds, roles, hashes, evidence identity,
record identity, active/historical membership, summary counts, artifact
identity, run identity, and receipt identity. Reopening revalidates the full
source digest and the exact span text. Invalid evidence is omitted with an
explicit reason; compact retrieval text is never used as fallback evidence.

## Replacement

The compiler processes drafts by:

```text
session timestamp -> source occurrence ID -> proposal ordinal
```

It maintains one current record for each exact `(case_id, kind, state_key)`.
Only an accepted draft updates that mapping. Additive records and different
state keys coexist. Rejected or duplicate updates leave the current record
unchanged. Historical records and replacement lineage remain in the artifact;
only active records enter retrieval.

## Reader projection

Retrieval and optional kernel lexical scoring use `record.text`. Before bounded
selection, a v2 record is projected from reopened spans:

```text
Memory topic: coffee-to-water ratio
Source date: 2024-02-13
Source evidence:
User: I normally brew coffee at a 1:16 ratio.
```

The complete rendered value counts against the reader character budget. If the
kernel can fit only a prefix of a v2 evidence value, the projection layer omits
that value instead of exposing partial evidence.
Records sharing an `evidence_id` are collapsed after retrieval depth; the
best-ranked record represents the value. Receipts retain every contributing
record ID, original rank, and component retrieval path.

## Compatibility

- V1 extractor and memory schemas remain explicit, read-only inputs.
- New extraction commands produce v2 only.
- V1 and v2 compiler receipts dispatch by exact schema.
- V1 paraphrases are never converted into evidence spans.
- V2 uses new extractor, artifact, record, evidence, run, and file identities.
- Selection policy, limits, ranking algorithms, and the kernel are unchanged.
