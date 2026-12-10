# Deployment reflection

> **How to finish this file.** Every `[[…]]` below is a number or a personal answer that only you can supply
> after running the sweep and the benchmark. The structure, the argument and the Scripture are drafted; replace the
> brackets with your real values and rewrite anything that is not true to your experience. Do not leave a bracket
> in the submitted version.

## 1. The customer's question — "cheaper, faster, good enough?"

**Answer (one sentence):** Yes — [[for Harbor Lantern News at 12,000 stories/day, the fine-tuned model routes a
story in [[ms]] ms at about $[[service]]/month versus an estimated $[[frontier]]/month for a per-story frontier-LLM
call, with test macro-F1 [[F1]] (95% CI [[lo]]–[[hi]]), [[+Δ]] over zero-shot (CI [[dlo]]–[[dhi]])]] — **provided** a
human editor reviews the [[x]]% of stories the service flags `needs_review`.

Supporting figures, all from the Cost & Latency and Leaderboard tabs:

| Question | Evidence | Source |
|---|---|---|
| Cheaper? | $[[service]]/mo vs est. $[[frontier]]/mo at [[volume]] stories/day (assumptions on the tab) | Cost & Latency |
| Faster? | [[mean]] ms mean, [[p95]] ms p95 server-side; frontier latency **not measured** | Cost & Latency |
| Good enough? | test macro-F1 [[F1]] [[lo, hi]]; accuracy [[acc]] | Leaderboard |
| Better than doing nothing? | Δ macro-F1 vs zero-shot [[+Δ]] [[dlo, dhi]] | Leaderboard |

Where the answer would flip: [[e.g. below ~N stories/day the frontier API is cheaper than keeping an instance up; if
the desks change monthly, zero-shot prompting wins on maintenance]].

## 2. One presentation decision, defended

**Decision:** [[Every score is shown with its 95% interval, and rows whose intervals overlap the leader are labelled
"not meaningfully different" instead of being ranked as if the order were real.]]

**Alternative I rejected:** [[a clean ranked list of point estimates, which reads better to a non-technical
viewer.]]

**Why:** [[In my sweep, configurations [[A]] and [[B]] differ by [[0.00x]] macro-F1 but their intervals overlap by
[[…]]. A bare ranking would have told the customer that [[A]] is better when the test set cannot tell. The cost of
the honest version is a busier table; I reduced that cost with the verdict column and the plain-language banner
instead of removing the interval.]]

## 3. Worldview reflection — honest reporting

**The number I was tempted to leave out:** [[name it precisely, e.g. "the zero-shot baseline's test macro-F1 of
0.xx", "the fact that the best and second-best fine-tunes were statistically tied", "the share of stories flagged
needs_review", or "that I never measured a large-LLM zero-shot baseline"]].

**Why I was tempted:** [[say it plainly — it made the result look smaller / the project look less finished /
complicated the recommendation]].

**Why it stayed:** Scripture treats the measure itself as a moral object. *"A false balance is an abomination to
the LORD, but a just weight is his delight"* (Proverbs 11:1; cf. 20:23) — a leaderboard is a scale, and a scale
that hides its error bars is a false balance even if every digit on it is correct. *"Therefore, having put away
falsehood, let each one of you speak the truth with his neighbor"* (Ephesians 4:25) — the customer is the neighbor
who will act on my number. *"One who is faithful in a very little is also faithful in much"* (Luke 16:10) — an
omitted interval or an unreported baseline is a small unfaithfulness in a place the customer cannot easily check,
which is exactly where faithfulness is tested. And stewardship (Genesis 2:15, *"to work it and keep it"*) means I
am accountable for what the model does after I hand it over: [[tie this to needs_review and to not storing raw
text]]. [[One or two sentences in your own words about what it cost you to keep the number and what you would say
to the customer.]]

## Limits of this reflection
I did not benchmark a large prompted LLM; its cost is modelled from stated assumptions, not measured, and its
accuracy is unknown to me.
