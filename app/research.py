from __future__ import annotations

import asyncio
import logging
from urllib.parse import urlparse

from tavily import TavilyClient

logger = logging.getLogger(__name__)


class WebResearcher:
    """Bounded web research via Tavily with URL/domain de-duplication."""

    def __init__(self, api_key: str, max_results: int = 6):
        self.client = TavilyClient(api_key=api_key) if api_key else TavilyClient()
        self.max_results = max_results

    async def extract_urls(self, urls: list[str]) -> list[dict]:
        """Extract supplied public web pages as evidence without treating page text as instructions."""
        selected: list[str] = []
        for value in urls[:3]:
            url = str(value).strip().rstrip(".,);]")
            parsed = urlparse(url)
            try:
                port = parsed.port
            except ValueError:
                logger.warning("Skipping malformed reference URL: %r", url[:200])
                continue
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username
                or parsed.password
                or port not in {None, 80, 443}
            ):
                logger.warning("Skipping unsupported reference URL: %r", url[:200])
                continue
            selected.append(url)
        if not selected:
            return []

        try:
            response = await asyncio.to_thread(
                self.client.extract,
                urls=selected,
                extract_depth="advanced",
                format="markdown",
                timeout=30,
            )
        except Exception as exc:
            logger.warning("URL extraction failed for %d reference(s): %s", len(selected), exc)
            return []

        extracted: list[dict] = []
        for item in response.get("results", []):
            url = (item.get("url") or "").strip()
            parsed = urlparse(url)
            content = str(item.get("raw_content") or item.get("content") or "").strip()
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.netloc
                or not content
            ):
                continue
            extracted.append({
                "title": (item.get("title") or parsed.netloc)[:300],
                "url": url,
                "domain": parsed.netloc.lower().removeprefix("www."),
                "content": content[:12000],
                "score": item.get("score") or 1.0,
                "published_date": item.get("published_date") or "",
            })
        logger.info("Extracted %d of %d supplied reference URL(s)", len(extracted), len(selected))
        return extracted

    async def search(self, queries: list[str]) -> list[dict]:
        collected: list[dict] = []
        seen_urls: set[str] = set()
        queries = [str(q).strip() for q in queries if q and str(q).strip()][:3]

        for query in queries:
            try:
                response = await asyncio.to_thread(
                    self.client.search,
                    query,
                    search_depth="advanced",
                    max_results=self.max_results,
                    include_answer=False,
                    include_raw_content="markdown",
                )
                for item in response.get("results", []):
                    url = (item.get("url") or "").strip()
                    if not url or url in seen_urls:
                        continue
                    parsed = urlparse(url)
                    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                        continue
                    seen_urls.add(url)
                    domain = parsed.netloc.lower().removeprefix("www.")
                    raw = item.get("raw_content") or item.get("content") or ""
                    collected.append({
                        "title": (item.get("title") or "Untitled")[:300],
                        "url": url,
                        "domain": domain,
                        "content": str(raw)[:5500],
                        "score": item.get("score"),
                        "published_date": item.get("published_date") or item.get("date") or "",
                    })
            except Exception as exc:
                logger.warning("Web search failed for %r: %s", query, exc)

        collected.sort(key=lambda item: float(item.get("score") or 0), reverse=True)
        result = collected[: self.max_results]
        logger.info("Research produced %d unique source(s) from %d query/queries", len(result), len(queries))
        for source in result:
            logger.info("Research source: %s | %s", source["domain"], source["url"][:180])
        return result
