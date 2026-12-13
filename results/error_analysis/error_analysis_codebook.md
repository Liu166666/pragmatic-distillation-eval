# Final T4 error analysis codebook

One primary category per regression record; baseline correct, distilled incorrect, using V0 and unchanged official gold. Use context, candidates and selected/gold texts only. Do not infer hidden reasoning or confidence. Final sample: 60 Qwen and 60 Llama records. Original human annotations and notes are retained in `error_type` and `analysis_notes`; the new columns are a deterministic rename/grouping, not reannotation.

| Original label | Final fine-grained category | Main category |
|---|---|---|
| Entity / Proposition Tracking Error | Entity / Proposition Confusion | Contextual Interpretation Errors |
| Polarity Error | Polarity Reversal | Contextual Interpretation Errors |
| Uncertainty / Hedging Bias | Excessive Uncertainty | Inference Strength Errors |
| Over-inference | Over-Inference | Inference Strength Errors |
| Quantifier Weakening | Weaker Quantification | Inference Strength Errors |
| Semantic Overlap Selection Error | Semantic Overlap | Interpretation Precision Errors |
| Answer Underspecification | Lack of Specificity | Interpretation Precision Errors |

Definitions: entity/proposition confusion concerns wrong entities, speakers or relations; polarity reversal concerns a reversed proposition; excessive uncertainty concerns unnecessary hedging; over-inference concerns stronger unsupported interpretations; weaker quantification concerns loss of supported quantity; semantic overlap concerns near-equivalent alternatives; lack of specificity concerns omission of reference-specific detail. Counts describe the sample only. See thesis Sections 3.6, 4.4 and Appendix B.
