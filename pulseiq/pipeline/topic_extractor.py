"""Agent 1 — TopicExtractor.

Standard path: concurrent LLM calls (Semaphore(5)), topic cache per review_id.
Embeddings path (--use-embeddings): K-means cluster → 1 LLM call per cluster.
"""

from __future__ import annotations

import asyncio
import sys

from rich import print as rprint

from pulseiq.models.schemas import (
    AnnotatedReview,
    RawReview,
    TopicExtractionOutput,
    TopicMention,
)
from pulseiq.utils.cache import CacheManager
from pulseiq.utils.llm_client import LLMClient

_PROMPT_TEMPLATE = """\
Analyse this review and extract topic mentions.
Review: "{text}" | Rating: {rating}/5
Topics: FOOD_QUALITY, SERVICE_SPEED, STAFF_ATTITUDE, PRICE_VALUE, AMBIENCE, \
CLEANLINESS, PORTION_SIZE, CONSISTENCY, PARKING, OTHER
Return JSON: {{"review_id": "{review_id}", "topics": [{{"topic_name":"...","sentiment":"...",\
"intensity":1-5,"specific_quote":"..."}}]}}
Empty topics list is valid if review has no extractable topics.\
"""

_SEMAPHORE = asyncio.Semaphore(5)


class TopicExtractor:
    def __init__(
        self,
        llm: LLMClient,
        cache: CacheManager,
        use_embeddings: bool = False,
    ) -> None:
        self.llm = llm
        self.cache = cache
        self.use_embeddings = use_embeddings

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    async def run(self, reviews: list[RawReview]) -> list[AnnotatedReview]:
        if not reviews:
            return []

        if self.use_embeddings:
            return await self._run_with_embeddings(reviews)
        return await self._run_standard(reviews)

    # ------------------------------------------------------------------
    # Standard path
    # ------------------------------------------------------------------

    async def _run_standard(self, reviews: list[RawReview]) -> list[AnnotatedReview]:
        tasks = [self._extract_single(r) for r in reviews]
        outputs = await asyncio.gather(*tasks, return_exceptions=True)

        annotated: list[AnnotatedReview] = []
        for review, result in zip(reviews, outputs):
            if isinstance(result, Exception):
                rprint(f"[yellow]  topic skip {review.review_id}: {result}[/yellow]")
                topics: list[TopicMention] = []
            else:
                topics = result.topics

            clean = AnnotatedReview.sanitise_quotes(review.review_text, topics)
            annotated.append(AnnotatedReview(raw=review, topics=clean))

        return annotated

    async def _extract_single(self, review: RawReview) -> TopicExtractionOutput:
        # Cache hit — topic extractions are permanent; same review never re-runs
        cached = self.cache.get_topics(review.review_id)
        if cached is not None:
            return TopicExtractionOutput(review_id=review.review_id, topics=cached)

        # Short or empty reviews yield no topics without an LLM call
        if not review.review_text or len(review.review_text.strip()) < 10:
            empty = TopicExtractionOutput(review_id=review.review_id, topics=[])
            self.cache.set_topics(review.review_id, [])
            return empty

        prompt = _PROMPT_TEMPLATE.format(
            text=review.review_text[:600],
            rating=review.rating,
            review_id=review.review_id,
        )

        async with _SEMAPHORE:
            output = await asyncio.to_thread(
                self.llm.complete_structured, prompt, TopicExtractionOutput
            )

        # Ensure review_id is consistent regardless of what the LLM returned
        output = TopicExtractionOutput(
            review_id=review.review_id,
            topics=output.topics,
        )
        self.cache.set_topics(review.review_id, output.topics)
        return output

    # ------------------------------------------------------------------
    # Embeddings path (--use-embeddings)
    # ------------------------------------------------------------------

    async def _run_with_embeddings(self, reviews: list[RawReview]) -> list[AnnotatedReview]:
        try:
            from sentence_transformers import SentenceTransformer
            from sklearn.cluster import KMeans
        except ImportError as e:
            rprint(f"[yellow]Embeddings deps missing ({e}); falling back to standard path[/yellow]")
            return await self._run_standard(reviews)

        # Separate cached reviews — they don't need clustering
        cached_map: dict[str, list[TopicMention]] = {}
        uncached: list[RawReview] = []
        for r in reviews:
            hit = self.cache.get_topics(r.review_id)
            if hit is not None:
                cached_map[r.review_id] = hit
            elif r.review_text and len(r.review_text.strip()) >= 10:
                uncached.append(r)
            else:
                cached_map[r.review_id] = []

        if not uncached:
            rprint("[green]  Embeddings: all reviews cached[/green]")
            return self._build_annotated(reviews, cached_map)

        rprint(f"[dim]  Embeddings: encoding {len(uncached)} reviews…[/dim]")
        model = await asyncio.to_thread(
            SentenceTransformer, "all-MiniLM-L6-v2"
        )
        texts = [r.review_text[:600] for r in uncached]
        embeddings = await asyncio.to_thread(model.encode, texts)

        k = min(20, max(1, len(uncached) // 5))
        rprint(f"[dim]  K-means k={k} on {len(uncached)} reviews[/dim]")
        km = KMeans(n_clusters=k, random_state=42, n_init="auto")
        labels = await asyncio.to_thread(km.fit_predict, embeddings)

        # Pick representative (closest to centroid) per cluster
        import numpy as np
        cluster_topics: dict[int, list[TopicMention]] = {}
        tasks = []
        cluster_ids = []
        for c in range(k):
            members_idx = [i for i, lb in enumerate(labels) if lb == c]
            if not members_idx:
                continue
            centroid = km.cluster_centers_[c]
            dists = [
                float(np.linalg.norm(embeddings[i] - centroid))
                for i in members_idx
            ]
            rep_idx = members_idx[int(np.argmin(dists))]
            tasks.append(self._extract_single(uncached[rep_idx]))
            cluster_ids.append(c)

        results = await asyncio.gather(*tasks, return_exceptions=True)
        for c, result in zip(cluster_ids, results):
            cluster_topics[c] = result.topics if not isinstance(result, Exception) else []

        # Assign cluster topics to all members
        for i, review in enumerate(uncached):
            c = int(labels[i])
            topics = cluster_topics.get(c, [])
            # Re-sanitise quotes for the actual review text (not the representative's)
            clean = AnnotatedReview.sanitise_quotes(review.review_text, topics)
            cached_map[review.review_id] = clean
            self.cache.set_topics(review.review_id, clean)

        return self._build_annotated(reviews, cached_map)

    def _build_annotated(
        self,
        reviews: list[RawReview],
        topic_map: dict[str, list[TopicMention]],
    ) -> list[AnnotatedReview]:
        return [
            AnnotatedReview(raw=r, topics=topic_map.get(r.review_id, []))
            for r in reviews
        ]


# ---------------------------------------------------------------------------
# __main__ — smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import collections

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

    parser = argparse.ArgumentParser(description="TopicExtractor smoke test")
    parser.add_argument("business_name")
    parser.add_argument("location")
    parser.add_argument("--use-embeddings", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="Force re-scrape even if cached")
    args = parser.parse_args()

    async def _main() -> None:
        from pulseiq.models.schemas import Platform, ScraperInput
        from pulseiq.pipeline.scraper import ReviewScraper

        cache = CacheManager()
        llm = LLMClient()

        # Load reviews from cache (Agent 0 must have run first)
        scraper = ReviewScraper(cache, fresh=False)
        scraper_out = await scraper.run(
            ScraperInput(
                business_name=args.business_name,
                location=args.location,
                platforms=[Platform.GOOGLE],
                max_reviews=150,
                fresh=args.fresh,
            )
        )
        reviews = scraper_out.reviews
        rprint(f"\nLoaded {len(reviews)} reviews (from_cache={scraper_out.from_cache})")

        extractor = TopicExtractor(llm, cache, use_embeddings=args.use_embeddings)

        # --- First run ---
        rprint("\n[bold]Run 1 (LLM):[/bold]")
        annotated = await extractor.run(reviews)

        topic_counts: dict[str, int] = collections.defaultdict(int)
        reviews_with_topics = 0
        for ar in annotated:
            if ar.topics:
                reviews_with_topics += 1
                for t in ar.topics:
                    topic_counts[t.topic_name.value] += 1

        rprint(f"  Reviews processed : {len(annotated)}")
        rprint(f"  Reviews with topics: {reviews_with_topics}")
        rprint("\n  Topic distribution:")
        for topic, cnt in sorted(topic_counts.items(), key=lambda x: -x[1]):
            bar = "█" * cnt
            rprint(f"    {topic:20s} {cnt:3d}  {bar}")

        # --- Second run (should be all cache hits) ---
        rprint("\n[bold]Run 2 (cache):[/bold]")
        annotated2 = await extractor.run(reviews)
        hits = sum(
            1 for r in reviews
            if cache.get_topics(r.review_id) is not None
        )
        rprint(f"  Cache hits: {hits}/{len(reviews)} ({hits/len(reviews)*100:.0f}%)")
        rprint("  All topic lists match:", all(
            {t.topic_name for t in a1.topics} == {t.topic_name for t in a2.topics}
            for a1, a2 in zip(annotated, annotated2)
        ))

    asyncio.run(_main())
