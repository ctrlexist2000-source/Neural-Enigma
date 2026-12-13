# Experiment 002: Pre-registered stratified reserve inventory

**Status:** Ordered candidates fixed before the first lexical judgement.  
**No candidate is accepted.** All decisions remain pending until the two independent reviews and tokenisation checks are complete.

## Primary inventory semantic strata

The current 31 candidates are classified before review as:
- Aquatic animals: 14
- Terrestrial animals and organisms: 9
- Other count nouns: 8

These are broad sampling strata, not claims that the nouns are linguistically or semantically interchangeable.

## Replacement rule

A rejected, conditional, or tokenisation-failing noun is replaced only by the next eligible candidate in the same semantic stratum. Do not replace a fish with a facility or a bird with a document merely to reach 31 items.

The reserve order is fixed within each stratum below. A candidate that fails either independent lexical review or tokenisation is skipped as a whole noun. If a stratum runs out of accepted reserves, stop and amend the protocol before generating the final dataset.

## Ordered reserve candidates

### Aquatic animals (6)
1. `hake` — Fish name; candidate invariant written form.
2. `bream` — Fish name; candidate invariant written form.
3. `grouper` — Fish name; candidate invariant invariant written form.
4. `snapper` — Fish name; candidate invariant written form.
5. `mullet` — Fish name; candidate invariant written form.
6. `bonito` — Fish name; candidate invariant written form.

### Terrestrial animals and organisms (6)
1. `oryx` — Antelope species; singular and plural may share the written form, with variant plural usage to audit.
2. `kudu` — Antelope species; singular and plural may share the written form, with variant plural usage to audit.
3. `nilgai` — Antelope species; invariant plural is a candidate usage to audit.
4. `kakapo` — Parrot species; invariant plural is a candidate usage, with regular plural variant to audit.
5. `snipe` — Bird name; invariant plural may be restricted to game/hunting usage.
6. `woodcock` — Bird name; invariant plural may be restricted to game/hunting usage.

### Other count nouns (8)
1. `craft` — Count noun in the vessel/vehicle sense; identical singular and plural form.
2. `gasworks` — Industrial facility; listed as identical singular/plural form in grammar references.
3. `waterworks` — Water-supply facility; candidate identical singular/plural form.
4. `works` — Count noun in the factory/industrial facility sense; identical singular/plural form.
5. `précis` — Count noun meaning a summary; listed with identical singular/plural form.
6. `rendezvous` — Count noun meaning a meeting/place; listed with identical singular/plural form.
7. `Swiss` — Count noun referring to a Swiss person; identical singular/plural form.
8. `Inuit` — Count noun referring to an Inuit person; identical singular/plural form.

## Stratified noun split

Once the final 31 accepted nouns are fixed, allocate nouns by semantic stratum using deterministic seed `0`, with independent RNG streams per stratum. Use these pre-registered quotas:

| Stratum | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Aquatic animals | 5 | 5 | 4 | 14 |
| Terrestrial animals and organisms | 3 | 3 | 3 | 9 |
| Other count nouns | 3 | 2 | 3 | 8 |
| **Total** | **11** | **10** | **10** | **31** |

If replacements change stratum totals, preserve the stratum totals by replacing only within stratum. If the final stratum totals differ from 14/9/8 because a stratum cannot supply enough accepted nouns, stop and revise the split quotas before generation. Do not silently fall back to an unstratified random split.

## Source basis and limitations

The Cambridge Grammar of English lists `gasworks`, `précis`, and `rendezvous` among count nouns with identical singular and plural forms. A separate English grammar reference lists `craft`, `gasworks`, and `works` (factory) as examples. These references establish candidacy only. They do not establish naturalness in all 12 experimental determiner contexts.

Sources:
- Cambridge Grammar of English, section on nouns and determiners: https://staff.tiiame.uz/storage/users/265/books/pBkcWrl0T1OaQwV48PzkBTJ1hpobMvDeutsWaAnY.pdf
- English Grammar, “Nouns with the Same Singular and Plural Forms”: https://ur.knute.edu.ua/bitstreams/2d0ebc2b-16a8-42b6-bf7b-34c0af70afa1/download

The animal candidates may have alternative regular plurals or register restrictions. Those possibilities must be evaluated, not assumed away.
