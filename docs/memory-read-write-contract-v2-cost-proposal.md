# Six-Case Source-Backed Extraction Cost Proposal

No paid calls are authorized by this proposal.

## Scope

Run one already-inspected development case from each family:

1. Single-session user.
2. Multi-session.
3. Preference.
4. Temporal.
5. Knowledge update.
6. Assistant-authored evidence.

Freeze the dataset revision, exact case IDs, provider, endpoint family, model,
reasoning effort, output limit, prompt hash, and v2 output schema hash before
requesting approval.

## Price and cap

Use the chosen provider's current input and output prices as explicit CLI
inputs. First run `extract.py --plan` with the six fixed cases and no
credentials. Let the plan report:

```text
reserved_cost = sum(
  reserved_input_tokens * input_price
  + max_output_tokens * output_price
)
```

The approval request must include the generated plan, exact prices and their
source/date, expected call count, `reserved_cost_usd`, and a hard
`--max-cost` no greater than that reservation. Unknown request outcomes are not
retried automatically.

## Decision gate

Stop after the six cases and report accepted proposals, evidence-validation
rejections, gold-session recall, exact evidence-unit coverage, complete-support
cases, distinct selected sessions, duplicate evidence collapsed, and every
state replacement. Do not regenerate the 30-case artifact until those results,
the projected full-run price, and a recommendation receive separate approval.
