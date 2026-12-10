"""Concepts tab content: pre-training objectives, derived, with a task-suitability matrix."""
from __future__ import annotations

import pandas as pd
import streamlit as st


def render() -> None:
    st.header("Pre-training objectives: what each one teaches a model")
    st.markdown(
        "A pre-trained model is only as good a starting point as its **objective** is aligned with the "
        "downstream task. Notation: a token sequence $x = (x_1,\\dots,x_T)$, parameters $\\theta$, "
        "$\\mathcal{M}$ a random set of masked positions, $x_{\\setminus\\mathcal{M}}$ the corrupted input."
    )

    st.subheader("1 · Masked language modelling (MLM) — BERT-style encoders")
    st.latex(r"\mathcal{L}_{\text{MLM}}(\theta) \;=\; -\,\mathbb{E}_{x,\mathcal{M}}\sum_{t\in\mathcal{M}} \log p_\theta\!\left(x_t \mid x_{\setminus\mathcal{M}}\right)")
    st.markdown(
        "Roughly 15% of tokens are hidden and predicted from **both** left and right context, so each token "
        "gets a *bidirectional* representation. Derivation: maximise the likelihood of the hidden tokens "
        "given the visible ones, i.e. minimise the cross-entropy above. Only $|\\mathcal{M}|\\approx0.15T$ "
        "positions produce a learning signal per sequence. **Favors:** classification, tagging, retrieval, "
        "span extraction. **Weak at:** free-form generation (no left-to-right factorisation)."
    )

    st.subheader("2 · Causal language modelling (CLM) — GPT-style decoders")
    st.latex(r"\mathcal{L}_{\text{CLM}}(\theta) \;=\; -\,\mathbb{E}_{x}\sum_{t=1}^{T} \log p_\theta\!\left(x_t \mid x_{<t}\right)")
    st.markdown(
        "The chain rule $p(x)=\\prod_t p(x_t\\mid x_{<t})$ makes this the exact negative log-likelihood of the "
        "sequence, and **every** position supplies a gradient. A causal mask forbids attending to the future. "
        "**Favors:** generation, in-context / zero-shot prompting, instruction following at scale. "
        "**Weak at:** tasks that need the right-hand context for a token's representation, unless scaled up."
    )

    st.subheader("3 · Span corruption — T5-style encoder–decoder")
    st.latex(r"\mathcal{L}_{\text{span}}(\theta) \;=\; -\,\mathbb{E}_{x,\mathcal{S}}\sum_{j=1}^{|y|} \log p_\theta\!\left(y_j \mid y_{<j},\, x_{\setminus\mathcal{S}}\right),\qquad y=\text{(sentinel}_1,\ \text{span}_1,\ \text{sentinel}_2,\ \dots)")
    st.markdown(
        "Contiguous spans $\\mathcal{S}$ (mean length ≈ 3) are each replaced by one sentinel token in the "
        "encoder input; the decoder *generates* the dropped spans. It is MLM's bidirectional encoder fused with "
        "CLM's autoregressive decoder, and every task becomes text-to-text. **Favors:** summarisation, "
        "translation, generative QA, any input→output rewrite."
    )

    st.subheader("4 · Contrastive pre-training — sentence / embedding models")
    st.latex(r"\mathcal{L}_{\text{NCE}}(\theta) \;=\; -\,\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp\!\big(\operatorname{sim}(z_i, z_i^{+})/\tau\big)}{\sum_{j=1}^{N}\exp\!\big(\operatorname{sim}(z_i, z_j^{+})/\tau\big)},\qquad \operatorname{sim}(u,v)=\frac{u^\top v}{\lVert u\rVert\,\lVert v\rVert}")
    st.markdown(
        "Two views $(x_i,x_i^{+})$ of the same meaning are pulled together; the other $N-1$ in-batch items act "
        "as negatives ($\\tau$ is a temperature). The output is one vector per text whose **geometry** encodes "
        "similarity. **Favors:** semantic search, clustering, deduplication, and — as in this app's "
        "zero-shot baseline — nearest-label-description classification with *no* task training. "
        "**Weak at:** generation and token-level tasks."
    )

    st.subheader("Task-suitability matrix")
    matrix = pd.DataFrame(
        {
            "MLM": ["★★★", "★★★", "★", "★★", "★★"],
            "CLM": ["★★ (prompting)", "★★ (tagging via prompts)", "★★★", "★★★", "★"],
            "Span corruption": ["★★", "★★", "★★★", "★★★", "★"],
            "Contrastive": ["★★ (via label embeddings)", "★", "—", "—", "★★★"],
        },
        index=["Text classification", "Token tagging / NER", "Open-ended generation",
               "Summarisation / translation", "Semantic search / similarity"],
    )
    st.dataframe(matrix, use_container_width=True)
    st.caption("★★★ natural fit · ★★ workable · ★ poor fit · — not applicable. Qualitative guidance, not a benchmark.")

    st.subheader("What this deployment uses")
    st.markdown(
        "Both models share one **contrastively pre-trained** 22M-parameter encoder "
        "(`all-MiniLM-L6-v2`). The **zero-shot baseline** compares the text's embedding to an embedding of each "
        "label's description. The **fine-tuned** model adds a classification head and trains on about 2,800 labelled "
        "stories with cross-entropy, so any gain is attributable to fine-tuning, not to a bigger backbone."
    )

    st.subheader("When zero-shot prompting of a large model would beat our fine-tuned small one")
    st.markdown(
        "- **Few or no labels.** With a handful of examples, or a label set that changes every month, a large "
        "prompted model needs no training data; fine-tuning does.\n"
        "- **Moving or open-ended label set.** A new desk or topic costs one prompt edit for the LLM, but a "
        "new labelled set, a new sweep, and a redeploy for us.\n"
        "- **Reasoning, nuance, or long context.** Stories whose category depends on subtle inference are "
        "beyond a 22M-parameter encoder with a 128-token window.\n"
        "- **Low volume.** At a few hundred requests a day the frontier API's per-call price is smaller than "
        "the work of maintaining our own service.\n\n"
        "**Where fine-tuning wins:** high volume, a stable label set, a latency budget, and data that should "
        "not leave your infrastructure. See the *Cost & Latency* and *Experiment Leaderboard* tabs for the "
        "measured numbers behind that trade-off — and note that we did **not** run a large-LLM zero-shot "
        "baseline, so we cannot claim our model out-scores one; we only compare estimated cost."
    )
