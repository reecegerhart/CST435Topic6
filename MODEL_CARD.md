## Model details
- **Task:** route a news story (headline or short paragraph) to one of four desks: **World, Sports, Business, Sci/Tech**.
- **Architecture:** `sentence-transformers/all-MiniLM-L6-v2` (6-layer BERT-style encoder, 22M parameters, contrastively pre-trained) with a linear classification head, **fine-tuned end-to-end** with cross-entropy using the Hugging Face `Trainer`. The best epoch by validation macro-F1 is kept.
- **Selection:** four seeded configurations are swept (see the Leaderboard tab); the deployed checkpoint is the one with the highest **validation** macro-F1. The test split is used once, only to report.
- **Baseline:** the same encoder with **no training on the task** — the text's embedding is compared to an embedding of each desk's one-line description (zero-shot).
- **Serving:** CPU inference behind a FastAPI service; input is truncated to 128 tokens.

## Intended use
- Triage of English-language news-wire stories into four desks, **with a human editor in the loop**.
- Predictions with confidence below 0.60 are flagged `needs_review` so they go to a person instead of being auto-routed.
- A teaching and evaluation deployment of the fine-tuning workflow; the leaderboard, intervals and cost tab are part of the product.

## Training data
- A stratified sample of the public **AG News** benchmark (4 balanced classes), cleaned (HTML entities, URLs, backslash artefacts), de-duplicated **before** splitting, and split 70/15/15 into train/validation/test with a fixed seed. No normalised text appears in more than one split (checked in code and enforced by a unique hash in the database).
- Details, class balance and length statistics: `DATASET_CARD.md`.
- The customer's own stories were **not** used. Replace the loader's source with the customer's labelled export before relying on any number for their material.

## Evaluation
- Headline metric: **macro-F1** (each desk counts equally). Secondary: accuracy.
- Every metric is reported with a **95% percentile-bootstrap confidence interval**; improvement over zero-shot uses a **paired bootstrap** on the same test stories.
- Live numbers for the deployed run are shown above this card; the full table is on the Leaderboard tab.

## Limitations
- Trained on a **news-wire benchmark** from a particular period and style. Different genres (press releases, social posts, opinion pieces), other languages, or later events will degrade accuracy by an amount we have **not measured**.
- Only four fixed labels. Stories that fit two desks (e.g. a sports-business deal) are forced into one.
- 128-token window: long stories are judged on their opening only.
- Confidence scores are not calibrated probabilities, especially for the zero-shot baseline.
- We did **not** benchmark a large prompted LLM. A large model may be more accurate on ambiguous or new-topic stories; our comparison to it is **cost only**, and is an estimate.
- Intervals describe sampling uncertainty on this test set, not shift to new data.

## Foreseeable misuse and mitigations
- **Fully automatic routing of sensitive or breaking stories.** Mitigation: low-confidence outputs are flagged `needs_review`; the interface states that a human editor should confirm.
- **Re-purposing as a content-moderation, profiling or ranking tool.** The model learned topic, not harm, credibility or quality; it should not be used to judge people or sources.
- **Treating the demo's numbers as the customer's numbers.** Mitigation: the card and the app say the data is a public benchmark.
- **Bias from the source corpus.** Topic labels reflect a particular news outlet mix and period; coverage of some regions or communities may be thinner, so errors may not be evenly distributed. Check per-class errors on the customer's data before deployment.
- **Re-identification from logs.** Mitigation: raw text is never stored — only a salted SHA-256 hash, the length, and the model output.

## Privacy: what is persisted and what is not
- **Persisted:** the public training corpus (`documents`), every experiment's hyperparameters, metrics and Trainer log (`experiments`), and for each served prediction a salted text hash, text length, predicted class, confidence, latency, and the id of the experiment that served it (`predictions`).
- **Not persisted:** the text a user types or pastes, in any table or log.
