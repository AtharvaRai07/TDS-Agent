import asyncio

from app.research import WebResearcher


class FakeTavilyClient:
    def __init__(self):
        self.urls = None

    def extract(self, **kwargs):
        self.urls = kwargs["urls"]
        return {
            "results": [{
                "url": self.urls[0],
                "title": "Forecast guide",
                "raw_content": "Use a simple baseline.",
            }]
        }


def test_extract_urls_returns_page_content_as_source():
    async def run():
        researcher = WebResearcher("", max_results=3)
        fake = FakeTavilyClient()
        researcher.client = fake

        results = await researcher.extract_urls(["https://example.com/guide"])

        assert fake.urls == ["https://example.com/guide"]
        assert results == [{
            "title": "Forecast guide",
            "url": "https://example.com/guide",
            "domain": "example.com",
            "content": "Use a simple baseline.",
            "score": 1.0,
            "published_date": "",
        }]

    asyncio.run(run())


def test_extract_urls_skips_malformed_and_non_http_urls():
    async def run():
        researcher = WebResearcher("", max_results=3)
        fake = FakeTavilyClient()
        researcher.client = fake

        results = await researcher.extract_urls([
            "file:///etc/passwd",
            "https://example.com:bad/path",
        ])

        assert results == []
        assert fake.urls is None

    asyncio.run(run())
