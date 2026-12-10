"""Streamlit UI -- Cloud #1 (Streamlit Community Cloud).  FleetDeck.

THIN CLIENT. Tier boundary, enforced by the code below and by tests/test_ui_boundary.py:
  * no model weights load here (no torch / transformers import),
  * no SQL is written here: the only database access is ONE read-only PostgREST
    `select` on `experiments` with the public ANON key (RLS allows nothing else),
  * the service-role key is never present: the app refuses to start if it finds one,
  * everything else is an HTTPS call to the FastAPI service on Render.

Secrets come from the Streamlit secrets manager (see .streamlit/secrets.toml.example):
    API_URL, SUPABASE_URL, SUPABASE_ANON_KEY
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from shared.cost import CostAssumptions, project
from ui import concepts
from ui.leaderboard import EXPERIMENT_COLUMNS, SORT_OPTIONS, display_frame, prepare
from ui.service_client import ServiceClient, explain, is_service_role_key

st.set_page_config(page_title="FleetDeck", page_icon="🚀", layout="wide")


# --------------------------------------------------------------------- config
def _secret(name: str) -> str | None:
    try:
        return st.secrets[name]
    except Exception:
        return None


API_URL, SB_URL, SB_KEY = _secret("API_URL"), _secret("SUPABASE_URL"), _secret("SUPABASE_ANON_KEY")
missing = [n for n, v in (("API_URL", API_URL), ("SUPABASE_URL", SB_URL), ("SUPABASE_ANON_KEY", SB_KEY)) if not v]
if missing:
    st.error(f"Missing Streamlit secret(s): {', '.join(missing)}. Add them in the app's **Settings → Secrets** "
             "(see `ui/.streamlit/secrets.toml.example`).")
    st.stop()
if is_service_role_key(SB_KEY) or _secret("SUPABASE_SERVICE_KEY"):
    st.error("A privileged Supabase key was found in this tier's secrets. Remove it and use the **anon** key only. "
             "The interface tier must never hold the service-role key.")
    st.stop()

client = ServiceClient(API_URL)


@st.cache_resource
def anon_client():
    from supabase import create_client
    return create_client(SB_URL, SB_KEY)


def read_experiments() -> tuple[list[dict] | None, str]:
    """Read-only anon-key select on `experiments`. Returns (rows | None, error message)."""
    try:
        rows = anon_client().table("experiments").select(EXPERIMENT_COLUMNS).execute().data
        return rows, ""
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {str(e)[:160]}"


def ensure_service_ready(action: str) -> bool:
    """Make sure the API is up before an action; ride out a cold start visibly. Never fakes a result."""
    h = client.health()
    if h.ok:
        return True
    if h.kind == "cold_start":
        with st.status("The prediction service is waking up (free-tier cold start)…", expanded=True) as box:
            def tick(sec, res):
                box.update(label=f"Waking the service… {int(sec)}s (usually under a minute)")
            h = client.wait_until_ready(max_wait=90, interval=5, on_tick=tick)
            if h.ok:
                box.update(label="Service is awake.", state="complete", expanded=False)
                return True
            box.update(label="The service did not wake up in time.", state="error")
    what, todo = explain(h, action)
    st.error(what)
    st.info(todo)
    return False


# -------------------------------------------------------------------- sidebar
st.sidebar.title("🚀 FleetDeck")
st.sidebar.caption("Streamlit UI → FastAPI on Render → Supabase. This tier loads no model and writes no SQL.")


@st.fragment(run_every="10s")
def service_status():
    """Re-checks every 10 s, so a recovered service turns green without reloading the page."""
    h = client.health(timeout=6)
    if h.ok:
        st.success("🟢 Service ready")
    elif h.kind == "cold_start":
        st.warning("🟡 Service waking up… (cold start)")
    elif h.kind == "outage":
        st.error("🔴 Service unreachable (outage)")
    else:
        st.warning(f"🟠 Service degraded: {h.detail}")


with st.sidebar:
    service_status()

st.title("FleetDeck — fine-tuned vs. zero-shot, with the numbers")
st.caption("Customer brief: route incoming wire stories to the right newsroom desk.")

concepts_tab, try_tab, board_tab, cost_tab, card_tab = st.tabs(
    ["Concepts", "Try It", "Experiment Leaderboard", "Cost & Latency", "Model Card"])

with concepts_tab:
    concepts.render()

# ---------------------------------------------------------------------- Try It
EXAMPLES = {
    "— write your own —": "",
    "Sports": "The home side clinched the title with a stoppage-time penalty after a tense second half.",
    "Business": "Shares of the chipmaker jumped after quarterly earnings beat analyst estimates and it raised guidance.",
    "World": "Foreign ministers met in Geneva to negotiate a ceasefire as the border conflict entered its third week.",
    "Sci/Tech": "Researchers released an open-source language model that runs on a laptop without a graphics card.",
}


def call_both(text: str):
    payload = {"text": text, "source": "try_it"}
    with ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(client.post, "/predict", payload)
        f2 = ex.submit(client.post, "/predict_zero_shot", payload)
        return f1.result(), f2.result()


def render_output(col, title: str, subtitle: str, res):
    with col:
        st.subheader(title)
        st.caption(subtitle)
        if not res.ok:
            what, todo = explain(res, "this prediction")
            st.error(what)
            st.caption(todo)
            return
        d = res.data
        st.markdown(f"### {d['class_name']}")
        st.progress(min(max(d["confidence"], 0.0), 1.0), text=f"Confidence {d['confidence']:.0%}")
        if d["needs_review"]:
            st.warning("Low confidence — this story should go to a human editor.")
        st.bar_chart(pd.Series(d["probabilities"]), height=140)
        st.metric("Server time (model only)", f"{d['latency_ms']:.0f} ms",
                  help=f"Round trip from this page including network: {res.elapsed_ms:.0f} ms")
        if d["logged"]:
            st.caption(f"✅ Logged as prediction #{d['prediction_id']} (run: {d['experiment_name']}). "
                       "Your text is not stored — only a hash.")
        else:
            st.warning(d.get("warning") or "This prediction was NOT logged.")


with try_tab:
    st.header("Try it: same story, two models, side by side")
    st.markdown("The **fine-tuned** model was trained on labelled stories. The **zero-shot** model was not — it "
                "only compares your text to a one-line description of each desk.")
    choice = st.selectbox("Start from an example", list(EXAMPLES))
    text = st.text_area("Story text", value=EXAMPLES[choice], height=120, max_chars=2000,
                        key=f"text_{choice}", placeholder="Paste a headline or a paragraph…")
    if st.button("Classify with both models", type="primary", disabled=not text.strip()):
        st.session_state.pop("try_result", None)          # never keep an old result on screen
        if ensure_service_ready("this classification"):
            ft, zs = call_both(text.strip())
            st.session_state["try_result"] = (ft, zs, datetime.now().strftime("%H:%M:%S"))
    if "try_result" in st.session_state:
        ft, zs, when = st.session_state["try_result"]
        st.caption(f"Live result fetched at {when}.")
        c1, c2 = st.columns(2)
        render_output(c1, "Fine-tuned", "Trained on this task", ft)
        render_output(c2, "Zero-shot baseline", "No training on this task", zs)
        if ft.ok and zs.ok:
            if ft.data["class_name"] == zs.data["class_name"]:
                st.success(f"Both models send this story to **{ft.data['class_name']}**.")
            else:
                st.info(f"The models **disagree**: fine-tuned says **{ft.data['class_name']}**, zero-shot says "
                        f"**{zs.data['class_name']}**. The leaderboard tab shows how often each one is right.")

# ------------------------------------------------------------ Leaderboard
with board_tab:
    st.header("Experiment leaderboard")
    st.markdown("Read live from the experiment store. Every number comes with a **95% bootstrap confidence "
                "interval** — the range the score could plausibly take on a different sample of stories.")
    sort_label = st.selectbox("Rank by", list(SORT_OPTIONS))
    rows, err = read_experiments()
    if rows is None:
        st.error(f"Could not read the experiment store, so no leaderboard is shown ({err}).")
        st.info("Check `SUPABASE_URL` / `SUPABASE_ANON_KEY` in the app secrets, and that the project is not paused. "
                "Then press the button below — no page reload needed.")
        st.button("Retry")
    elif not rows:
        st.info("The experiment store is empty. Run `python -m training.run_sweep` to populate it.")
    else:
        df = prepare(rows, SORT_OPTIONS[sort_label])
        shown = display_frame(df)
        st.dataframe(
            shown, use_container_width=True, hide_index=True,
            column_config={c: st.column_config.NumberColumn(format="%.3f")
                           for c in ("Test macro-F1", "Test accuracy", "Δ F1 vs zero-shot", "Val macro-F1")}
            | {"Latency (ms/ex, CPU)": st.column_config.NumberColumn(format="%.1f")})
        st.caption("Click any column header to sort. Intervals sit next to each score. Rows marked "
                   "“not meaningfully different from leader” have overlapping intervals: the test set cannot "
                   "separate them, so don't pick between them on the point estimate alone.")

        chart_df = df.assign(label=df["name"]).dropna(subset=["test_macro_f1"])
        base = alt.Chart(chart_df).encode(y=alt.Y("label:N", sort=None, title=None))
        bars = base.mark_rule(strokeWidth=3).encode(
            x=alt.X("test_macro_f1_ci_low:Q", title="Test macro-F1 (point + 95% CI)", scale=alt.Scale(zero=False)),
            x2="test_macro_f1_ci_high:Q")
        pts = base.mark_point(size=90, filled=True).encode(x="test_macro_f1:Q", color="kind:N",
                                                           tooltip=["label", "test_macro_f1", "vs_leader"])
        st.altair_chart(bars + pts, use_container_width=True)

        ft_rows = df[df["kind"] == "fine_tune"]
        if not ft_rows.empty:
            top = ft_rows.sort_values("test_macro_f1", ascending=False).iloc[0]
            if top["vs_zero_shot"] == "better than zero-shot":
                st.success(f"Improvement over zero-shot for the best fine-tune: **{top['delta_f1']:+.3f}** macro-F1 "
                           f"(95% CI {top['delta_f1_ci_low']:+.3f} to {top['delta_f1_ci_high']:+.3f}) — "
                           "the interval excludes zero.")
            else:
                st.warning("The best fine-tune is **not** clearly better than zero-shot: its improvement interval "
                           "includes zero.")

# ------------------------------------------------------------ Cost & Latency
with cost_tab:
    st.header("Cost & latency")
    st.markdown("Posts a **fixed batch** (the first *n* test stories) to both models and measures time "
                "**on the server**, then compares against an **estimated** frontier-LLM bill.")
    n = st.slider("Batch size", 10, 200, 50, step=10)
    if st.button("Run benchmark", type="primary"):
        st.session_state.pop("bench", None)
        if ensure_service_ready("the benchmark"):
            with st.spinner("Running both models over the batch…"):
                r = client.post("/benchmark", {"n": n}, timeout=240)
            if r.ok:
                st.session_state["bench"] = (r.data, datetime.now().strftime("%H:%M:%S"))
            else:
                what, todo = explain(r, "the benchmark")
                st.error(what)
                st.info(todo)

    if "bench" in st.session_state:
        b, when = st.session_state["bench"]
        st.caption(f"Live benchmark fetched at {when}: {b['n']} stories, average {b['avg_chars']:.0f} characters each."
                   + ("" if b["logged"] else "  ⚠️ These calls could not be logged."))
        ft, zs = b["fine_tuned"], b["zero_shot"]
        c1, c2 = st.columns(2)
        for col, name, m in ((c1, "Fine-tuned (deployed)", ft), (c2, "Zero-shot baseline", zs)):
            with col:
                st.subheader(name)
                st.metric("Mean latency per story (server)", f"{m['mean_ms']:.1f} ms")
                st.write(f"median {m['p50_ms']:.1f} ms · 95th percentile {m['p95_ms']:.1f} ms · "
                         f"whole batch {m['total_ms']/1000:.2f} s")
                st.write(f"Accuracy on this batch: **{m['accuracy']:.1%}**")

        st.subheader(f"What it means for {b['scenario']['customer']}")
        a0 = b["assumptions"]
        st.markdown("**Assumptions (edit them — the numbers update):**")
        a1, a2, a3, a4 = st.columns(4)
        volume = a1.number_input("Stories per day", 100, 5_000_000, int(b["scenario"]["volume_per_day"]), step=500)
        in_p = a2.number_input("LLM input $/1M tokens", 0.0, 100.0, float(a0["frontier_input_usd_per_mtok"]))
        out_p = a3.number_input("LLM output $/1M tokens", 0.0, 500.0, float(a0["frontier_output_usd_per_mtok"]))
        svc = a4.number_input("Our service $/month", 0.0, 1000.0, float(a0["service_usd_per_month"]))
        a5, a6, a7 = st.columns(3)
        overhead = a5.number_input("Prompt overhead tokens", 0, 5000, int(a0["prompt_overhead_tokens"]))
        cpt = a6.number_input("Characters per token", 1.0, 10.0, float(a0["chars_per_token"]))
        util = a7.number_input("Max instance utilization", 0.05, 1.0, float(a0["max_utilization"]))
        assum = CostAssumptions(in_p, out_p, overhead, int(a0["output_tokens"]), cpt, svc, util)
        p = project(volume, b["avg_chars"], ft["mean_ms"], assum)

        k1, k2, k3 = st.columns(3)
        k1.metric("Frontier LLM (estimated)", f"${p['frontier_monthly']:,.0f}/mo",
                  help=f"${p['frontier_cost_per_1k']:.3f} per 1,000 stories")
        k2.metric("Our fine-tuned service", f"${p['service_monthly']:,.0f}/mo",
                  help=f"${p['service_cost_per_1k']:.4f} per 1,000 stories; {p['instances_needed']} instance(s)")
        k3.metric("Estimated monthly saving", f"${p['savings_monthly']:,.0f}")
        st.caption(
            f"**Assumptions behind these numbers:** frontier cost = ({overhead} prompt-overhead tokens + "
            f"{b['avg_chars']:.0f} chars ÷ {cpt:g} chars/token) × ${in_p:g}/1M input + {assum.output_tokens} output tokens × "
            f"${out_p:g}/1M. Ours = {p['instances_needed']} instance(s) × ${svc:g}/month, sized so the measured "
            f"{ft['mean_ms']:.1f} ms/story keeps one instance under {util:.0%} busy "
            f"(needed: {p['utilization']:.2%}). Prices are illustrative assumptions, **not vendor quotes**. "
            "We did not measure a frontier LLM's latency or accuracy; only its estimated price is modelled.")
        st.markdown(
            f"**Plain-language answer:** at {volume:,} stories a day, routing with our small model costs roughly "
            f"**${p['service_monthly']:,.0f} a month** versus about **${p['frontier_monthly']:,.0f}** for a "
            f"per-story LLM call — and each story is routed in about **{ft['mean_ms']:.0f} ms**.")

    st.divider()
    m = client.get("/metrics", timeout=15)
    if m.ok:
        st.subheader("Live counters from the predictions table")
        pl, lat = m.data["predictions_logged"], m.data["mean_logged_latency_ms"]
        st.write(f"Logged so far — fine-tuned: **{pl.get('fine_tuned', 0)}**, zero-shot: **{pl.get('zero_shot', 0)}**. "
                 "Mean logged latency — fine-tuned: "
                 f"**{lat.get('fine_tuned') or float('nan'):.1f} ms**, zero-shot: **{lat.get('zero_shot') or float('nan'):.1f} ms**.")
    else:
        st.caption("Live counters unavailable right now (service not reachable); no cached numbers are shown.")

# ---------------------------------------------------------------- Model card
with card_tab:
    st.header("Model card — deployed model")
    rows, err = read_experiments()
    dep = next((r for r in rows or [] if r.get("is_deployed")), None)
    zs = next((r for r in rows or [] if r.get("kind") == "zero_shot"), None)
    if dep:
        st.subheader("Live numbers for the deployed model")
        c = st.columns(4)
        c[0].metric("Deployed run", dep["name"])
        c[1].metric("Test macro-F1", f"{dep['test_macro_f1']:.3f}",
                    help=f"95% CI [{dep['test_macro_f1_ci_low']:.3f}, {dep['test_macro_f1_ci_high']:.3f}]")
        c[2].metric("Test accuracy", f"{dep['test_accuracy']:.3f}",
                    help=f"95% CI [{dep['test_accuracy_ci_low']:.3f}, {dep['test_accuracy_ci_high']:.3f}]")
        if zs:
            c[3].metric("Zero-shot macro-F1", f"{zs['test_macro_f1']:.3f}")
        st.caption(f"Base model `{dep['base_model']}` · trained on {dep['n_train']} stories · seed {dep['seed']} · "
                   f"git {dep.get('git_sha') or 'n/a'} · hyperparameters {dep['hyperparams']}")
    elif rows is None:
        st.warning(f"Live numbers unavailable ({err}); showing the static card only.")
    else:
        st.warning("No experiment is marked as deployed yet; showing the static card only.")
    card_path = ROOT / "MODEL_CARD.md"
    st.markdown(card_path.read_text(encoding="utf-8") if card_path.exists()
                else "`MODEL_CARD.md` is missing from the deployment.")
