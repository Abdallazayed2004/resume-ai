"""Jobs page — live job recommendations matched to the candidate's CV (JSearch)."""

import os

import streamlit as st

from backend.rag_pipeline import RAGPipeline
from backend.job_search import JSearchProvider, JSEARCH_COUNTRIES


@st.cache_data(show_spinner=False, ttl=1800)
def _cached_search(api_key: str, country: str, query: str, where: str, limit: int):
    """
    Cached JSearch call. Keyed on all args (hashable) so repeated identical
    searches don't burn the free-tier request quota for 30 minutes.
    Returns a list of plain dicts (cache-serializable).
    """
    provider = JSearchProvider(api_key=api_key, country=country)
    return [p.as_dict() for p in provider.search(query=query, location=where, limit=limit)]


def _has_jsearch() -> bool:
    return bool(os.environ.get("JSEARCH_API_KEY"))


def render_jobs_page(pipeline: RAGPipeline) -> None:
    st.markdown("## 💼 Job Recommendations")
    st.markdown(
        "Find live job postings that match your CV. Your resume is distilled into a "
        "search profile (role + top skills), then matched against live listings — each "
        "result links straight to the original posting."
    )
    st.divider()

    # ── Require a resume ────────────────────────────────────────────────
    if not st.session_state.get("resume_text"):
        st.info("Upload your resume first so we can match jobs to your skills.")
        if st.button("Go to Upload", key="jobs_goto_upload"):
            st.session_state["current_page"] = "upload"
            st.rerun()
        return

    # ── "No API key" fallback state ─────────────────────────────────────
    if not _has_jsearch():
        st.warning("⚠ Job search needs a free **JSearch (RapidAPI)** key (not yet set).")
        st.markdown(
            "**How to get it (free, ~2 minutes):**\n"
            "1. Open **https://rapidapi.com/letscrape-6bRBa3QguO5/api/jsearch**\n"
            "2. Sign up / log in to RapidAPI, then **Subscribe to Test → Basic (Free)**.\n"
            "3. On the **Endpoints** tab, copy the **`X-RapidAPI-Key`** value.\n"
            "4. Paste it below (or add `JSEARCH_API_KEY` to your `.env`).\n\n"
            "JSearch aggregates Google for Jobs (LinkedIn, Indeed, Wuzzuf, Bayt…) and "
            "**covers Egypt/MENA**."
        )
        with st.expander("Set JSearch API key", expanded=True):
            api_key = st.text_input(
                "JSEARCH_API_KEY", type="password", key="jsearch_key_input",
                placeholder="your RapidAPI key",
            )
            if st.button("Apply Key", key="apply_jsearch"):
                if api_key.strip():
                    os.environ["JSEARCH_API_KEY"] = api_key.strip()
                    # Activate on the live (cached) pipeline immediately
                    pipeline.job_search = JSearchProvider(
                        api_key=api_key.strip(),
                        country=os.environ.get("JSEARCH_COUNTRY", "eg"),
                    )
                    st.success("JSearch key set! You can search now.")
                    st.rerun()
                else:
                    st.warning("Please enter your RapidAPI key.")
        return

    # ── Controls ────────────────────────────────────────────────────────
    default_country = os.environ.get("JSEARCH_COUNTRY", "eg").lower()
    default_idx = JSEARCH_COUNTRIES.index(default_country) if default_country in JSEARCH_COUNTRIES else 0

    c1, c2, c3 = st.columns([1, 2, 1])
    with c1:
        country = st.selectbox("Country", JSEARCH_COUNTRIES, index=default_idx, key="jobs_country")
    with c2:
        location = st.text_input(
            "City / area (optional)",
            value=st.session_state.get("job_location", ""),
            placeholder="e.g. Cairo",
            key="jobs_location",
        )
    with c3:
        limit = st.slider("Results", min_value=5, max_value=30, value=12, key="jobs_limit")

    if st.button("🔍 Find Matching Jobs", type="primary", key="jobs_search_btn"):
        with st.spinner("Analysing your CV and searching live listings…"):
            try:
                profile = pipeline.llm_engine.extract_job_search_profile(
                    st.session_state.get("resume_text", ""),
                    st.session_state.get("job_text", ""),
                )
                title = profile.get("job_title", "").strip()
                kws = profile.get("keywords", [])[:4]
                query = " ".join(filter(None, [title, *kws])).strip() or "developer"

                results = _cached_search(
                    os.environ["JSEARCH_API_KEY"],
                    country,
                    query,
                    location.strip(),
                    limit,
                )
                st.session_state["job_matches"] = results
                st.session_state["job_query"] = query
                st.session_state["job_location"] = location.strip()
            except Exception as e:
                st.error(f"Job search failed: {e}")

    # ── Results ─────────────────────────────────────────────────────────
    results = st.session_state.get("job_matches", [])
    query = st.session_state.get("job_query", "")

    if query:
        st.caption(f"Search query: `{query}`  ·  {len(results)} result(s)")
        st.divider()

    if results:
        for job in results:
            with st.container(border=True):
                st.markdown(f"### {job.get('title', 'Untitled role')}")
                meta_bits = [
                    b for b in [
                        job.get("company"),
                        job.get("location"),
                        (f"💰 {job['salary']}" if job.get("salary") else ""),
                        (f"via {job['source']}" if job.get("source") else ""),
                    ] if b
                ]
                if meta_bits:
                    st.caption("  ·  ".join(meta_bits))
                if job.get("snippet"):
                    st.write(job["snippet"])
                if job.get("url"):
                    st.link_button("View & Apply →", job["url"])
    elif query:
        st.info(
            "No matching postings found. Try a different country/location, or broaden "
            "the skills in your resume."
        )
