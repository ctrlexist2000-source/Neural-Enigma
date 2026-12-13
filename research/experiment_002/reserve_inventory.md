# Experiment 002: Pre-registered reserve noun inventory

**Status:** Ordered candidate list fixed before the first lexical judgement.  
**Purpose:** Replace whole nouns from the primary candidate inventory only when they receive `Conditional` or `Reject`, or fail the pre-registered tokenisation check.  
**Order:** Fixed below. Do not reorder candidates in response to audit outcomes.

## Ordered reserve list

1. `hake` — Common edible fish name; listed with an unchanged singular/plural form.
2. `bream` — Common fish name; listed with an unchanged singular/plural form.
3. `grouper` — Fish name; listed with an unchanged singular/plural form.
4. `snapper` — Fish name; listed with an unchanged singular/plural form.
5. `mullet` — Fish name; listed with an unchanged singular/plural form.
6. `bonito` — Fish name; listed with an unchanged singular/plural form.
7. `char` — Fish name; listed with an unchanged singular/plural form.
8. `chub` — Fish name; listed with an unchanged singular/plural form.
9. `dace` — Fish name; listed with an unchanged singular/plural form.
10. `tench` — Fish name; listed with an unchanged singular/plural form.
11. `turbot` — Fish name; listed with an unchanged singular/plural form.
12. `tarpon` — Fish name; listed with an unchanged singular/plural form.
13. `scad` — Fish name; listed with an unchanged singular/plural form.
14. `skate` — Fish name; listed with an unchanged singular/plural form.
15. `skipjack` — Fish name; listed with an unchanged singular/plural form.

## Eligibility rules

- These are reserve candidates, not accepted nouns.
- Every reserve noun receives the same 12-context lexical audit as a primary candidate.
- Only `Accept` nouns can enter the final 31-noun inventory.
- Every reserve noun must also pass the same GPT-2 tokenizer consistency check: the complete noun-span token-ID sequence must be identical across all 360 generated contexts.
- A reserve noun that is `Conditional`, `Reject`, or fails tokenisation is skipped as a whole noun. Continue to the next candidate in the fixed order.
- Do not remove individual determiner contexts or change the acceptance criteria.
- If the reserve list is exhausted before 31 accepted nouns are available, stop and revise the protocol before dataset generation.

## Basis for candidate selection

The American Fisheries Society's *Guide to Fisheries Science and Technology* Appendix C lists the selected fish names among names whose singular and plural forms are the same. This supports their candidacy as invariant written forms, but does not establish that all 12 determiner constructions are natural in the intended sentence contexts. That is the purpose of the lexical audit.

Source: [American Fisheries Society, Appendix C: Plurals of Fish Names](https://fisheries.org/docs/pub_style18.pdf).

**Important:** This list is frozen as an ordered reserve candidate list, not as a list of linguistically validated items. All judgements remain pending.
