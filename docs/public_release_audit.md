# GitHub release candidate — audit

- Original source archive preserved. Existing inference and analysis Python files under src/ and scripts/ unchanged; one new public numerical check script added.
- PUB source and processed texts withheld pending upstream permission checks. T4/T14 prediction and T4 case text omitted; all numerical fields and 120 annotation labels retained. Detailed notes retained in local archive only.
- GSM8K C.6 prediction files and summary byte-identical to source. MIT license notice included.
- Original primary summary and bootstrap scripts executed successfully on public records; four summary and two significance CSV files byte-identical to source outputs.
- Public numerical checks passed: 24,084 original PUB records, 42,756 sensitivity records, 2,000 GSM8K predictions, 120 T4 annotation IDs and category totals.
- Basic regex scan for common credentials and absolute user paths returned no matches after tokenizer metadata removal. This is not a comprehensive secret scan or legal certification.
- No new GPU inference. Full-archive tests requiring withheld text not run on this release. Historical hashes refer to unmodified original archive; new release hashes supplied separately.
- Before public release: author reviews repository contents, confirms rights in own code and annotations, and determines whether upstream PUB terms impose further restrictions on numerical derivatives. No repository-wide license assigned.
