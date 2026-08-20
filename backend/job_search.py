"""
Job Search Module
=================
Pluggable job-listing search behind a small provider interface, so the app can
swap data sources without touching the pipeline or UI.

Primary implementation: **Adzuna** (free official API).

    ⚠ Regional coverage note
    ------------------------
    Adzuna's free API only supports a FIXED set of countries (see
    ``ADZUNA_COUNTRIES``). Egypt / most of MENA are NOT covered, so Adzuna will
    not return Wuzzuf-style Egyptian listings. For real Egypt/MENA coverage add
    a MENA-capable provider (e.g. JSearch/RapidAPI, Jooble, or Careerjet) as a
    new ``JobSearchProvider`` subclass — the rest of the app needs no changes.

Credentials come from the environment (mirrors the GROQ_API_KEY pattern):
    ADZUNA_APP_ID, ADZUNA_APP_KEY, and optionally ADZUNA_COUNTRY (default 'gb').
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List

import requests

logger = logging.getLogger(__name__)

# Countries the Adzuna API supports (ISO-ish codes Adzuna expects). Egypt is
# intentionally absent because Adzuna does not offer it.
ADZUNA_COUNTRIES = {
    "gb", "us", "at", "au", "br", "ca", "de", "es", "fr", "in", "it",
    "mx", "nl", "nz", "pl", "sg", "za", "ch",
}

# JSearch (RapidAPI) accepts ISO 3166 alpha-2 country codes and — unlike Adzuna —
# DOES cover Egypt and the wider MENA region. A curated, MENA-first shortlist for
# the UI selector (JSearch itself supports many more).
JSEARCH_COUNTRIES = [
    "eg", "ae", "sa", "qa", "kw", "bh", "om", "jo", "ma", "dz", "tn",
    "us", "gb", "de", "fr", "ca", "in", "au",
]

DEFAULT_TIMEOUT = 15  # seconds


@dataclass
class JobPosting:
    """A single normalized job listing, provider-agnostic."""
    title: str
    company: str
    location: str
    url: str
    source: str = ""
    snippet: str = ""
    salary: str = ""

    # dataclass fields kept explicit so JobPosting.__dict__ is cache-serializable
    def as_dict(self) -> dict:
        return {
            "title": self.title,
            "company": self.company,
            "location": self.location,
            "url": self.url,
            "source": self.source,
            "snippet": self.snippet,
            "salary": self.salary,
        }


class JobSearchProvider(ABC):
    """Interface every job-search backend must implement."""

    name: str = "provider"

    @abstractmethod
    def search(self, query: str, location: str = "", limit: int = 12) -> List[JobPosting]:
        """Return up to ``limit`` normalized JobPosting results."""
        raise NotImplementedError


class AdzunaProvider(JobSearchProvider):
    """
    Adzuna Jobs API provider.

    Docs: https://developer.adzuna.com/  (register a free app to get an
    app_id + app_key). Endpoint shape:
        https://api.adzuna.com/v1/api/jobs/{country}/search/{page}
            ?app_id=...&app_key=...&what=...&where=...&results_per_page=...
    """

    name = "Adzuna"

    def __init__(self, app_id: str, app_key: str, country: str = "gb"):
        self.app_id = app_id
        self.app_key = app_key
        self.country = (country or "gb").lower()
        if self.country not in ADZUNA_COUNTRIES:
            # Not fatal — surfaced clearly so the UI/user can pick a supported one.
            logger.warning(
                "Adzuna does not support country '%s'. Supported: %s. "
                "Requests will likely fail until a supported country is selected.",
                self.country, ", ".join(sorted(ADZUNA_COUNTRIES)),
            )

    def search(self, query: str, location: str = "", limit: int = 12) -> List[JobPosting]:
        if not self.app_id or not self.app_key:
            raise RuntimeError("Adzuna credentials missing (ADZUNA_APP_ID / ADZUNA_APP_KEY).")

        url = f"https://api.adzuna.com/v1/api/jobs/{self.country}/search/1"
        params = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "what": query,
            "results_per_page": max(1, min(limit, 50)),
            "content-type": "application/json",
            "sort_by": "relevance",
        }
        if location:
            params["where"] = location

        try:
            resp = requests.get(url, params=params, timeout=DEFAULT_TIMEOUT)
        except requests.RequestException as exc:
            raise RuntimeError(f"Network error contacting Adzuna: {exc}") from exc

        if resp.status_code == 401:
            raise RuntimeError("Adzuna rejected the credentials (401). Check APP_ID / APP_KEY.")
        if resp.status_code == 429:
            raise RuntimeError("Adzuna rate limit reached (429). Try again later.")
        if resp.status_code >= 400:
            raise RuntimeError(f"Adzuna returned HTTP {resp.status_code}: {resp.text[:200]}")

        try:
            data = resp.json()
        except ValueError as exc:
            raise RuntimeError(f"Adzuna returned invalid JSON: {exc}") from exc

        postings: List[JobPosting] = []
        for item in data.get("results", [])[:limit]:
            company = (item.get("company") or {}).get("display_name", "") or "Unknown"
            loc = (item.get("location") or {}).get("display_name", "") or ""
            snippet = (item.get("description") or "").strip()
            if len(snippet) > 240:
                snippet = snippet[:240].rstrip() + "…"

            salary = ""
            smin, smax = item.get("salary_min"), item.get("salary_max")
            if smin and smax:
                salary = f"{int(smin):,} – {int(smax):,}"
            elif smin:
                salary = f"from {int(smin):,}"

            postings.append(JobPosting(
                title=item.get("title", "").strip() or "Untitled role",
                company=company,
                location=loc,
                url=item.get("redirect_url", ""),
                source="Adzuna",
                snippet=snippet,
                salary=salary,
            ))

        return postings


class JSearchProvider(JobSearchProvider):
    """
    JSearch (RapidAPI) provider — PRIMARY.

    JSearch aggregates Google for Jobs (LinkedIn, Indeed, Glassdoor, Wuzzuf,
    Bayt, etc.) and covers Egypt/MENA, so ``job_apply_link`` deep-links straight
    to the original posting. Get a free key at:
        https://rapidapi.com/letscrape-6bRBa3QguO5/api/jsearch

    Auth is via RapidAPI headers; the key comes from JSEARCH_API_KEY.
    """

    name = "JSearch"
    HOST = "jsearch.p.rapidapi.com"

    def __init__(self, api_key: str, country: str = "eg"):
        self.api_key = api_key
        self.country = (country or "eg").lower()

    def search(self, query: str, location: str = "", limit: int = 12) -> List[JobPosting]:
        if not self.api_key:
            raise RuntimeError("JSearch credential missing (JSEARCH_API_KEY).")

        # JSearch embeds location inside the free-text query; country is a param.
        q = query.strip()
        if location:
            q = f"{q} in {location.strip()}"

        # Current JSearch search endpoint is /search-v2 (returns {data: {jobs, cursor}}).
        url = f"https://{self.HOST}/search-v2"
        headers = {
            "X-RapidAPI-Key": self.api_key,
            "X-RapidAPI-Host": self.HOST,
        }
        params = {
            "query": q or "developer",
            "page": "1",
            "country": self.country,
        }

        try:
            resp = requests.get(url, headers=headers, params=params, timeout=DEFAULT_TIMEOUT)
        except requests.RequestException as exc:
            raise RuntimeError(f"Network error contacting JSearch: {exc}") from exc

        if resp.status_code in (401, 403):
            raise RuntimeError("JSearch rejected the key (401/403). Check JSEARCH_API_KEY / subscription.")
        if resp.status_code == 429:
            raise RuntimeError("JSearch rate limit reached (429). Free tier exhausted — try later.")
        if resp.status_code >= 400:
            raise RuntimeError(f"JSearch returned HTTP {resp.status_code}: {resp.text[:200]}")

        try:
            payload = resp.json()
        except ValueError as exc:
            raise RuntimeError(f"JSearch returned invalid JSON: {exc}") from exc

        # /search-v2: data is an object {"jobs": [...], "cursor": ...}. Be tolerant
        # of the older shape where data was a flat list.
        data = payload.get("data")
        if isinstance(data, dict):
            items = data.get("jobs") or []
        elif isinstance(data, list):
            items = data
        else:
            items = []

        postings: List[JobPosting] = []
        for item in items[:limit]:
            # Prefer structured city/state/country; the raw job_location string
            # from Google Jobs sometimes embeds "via <publisher>", which would
            # duplicate the source badge.
            loc_bits = [item.get("job_city"), item.get("job_state"), item.get("job_country")]
            loc = ", ".join(b for b in loc_bits if b)
            if not loc:
                # Fallback string can carry a "• via <publisher>" suffix — drop it.
                loc = (item.get("job_location") or "").split("•")[0].strip()

            snippet = (item.get("job_description") or "").strip()
            if len(snippet) > 240:
                snippet = snippet[:240].rstrip() + "…"

            # Prefer the pre-formatted salary string when present.
            salary = (item.get("job_salary_string") or item.get("job_salary") or "").strip()
            if not salary:
                smin, smax = item.get("job_min_salary"), item.get("job_max_salary")
                if smin and smax:
                    salary = f"{int(smin):,} – {int(smax):,}"
                elif smin:
                    salary = f"from {int(smin):,}"

            postings.append(JobPosting(
                title=item.get("job_title", "").strip() or "Untitled role",
                company=item.get("employer_name", "").strip() or "Unknown",
                location=loc,
                url=item.get("job_apply_link", "") or item.get("job_google_link", ""),
                source=item.get("job_publisher", "").strip() or "JSearch",
                snippet=snippet,
                salary=salary,
            ))

        return postings
