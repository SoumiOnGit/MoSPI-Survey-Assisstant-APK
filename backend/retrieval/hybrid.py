"""Hybrid retrieval: FAISS semantic + BM25 keyword, fused with RRF.

Reciprocal Rank Fusion (RRF) combines the two rankings without needing to
comparable-ize their raw scores (cosine ~0-1 vs BM25 0-30+):

    score(doc) = w_sem / (k + rank_sem) + (1 - w_sem) / (k + rank_kw)

with the standard k=60. A document found by only one retriever still earns
its single term. Ties break by row index so results are fully deterministic.

Why hybrid: an investigator asking "what do I do if the family grows its own
rice?" (NHIS imputed-value clause) never uses the manual's words — semantic
search catches it. An investigator asking "Q7.2 item 2" needs the exact code
— BM25 catches it. Fusion gets both.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from .abbreviations import AbbreviationIndex
from .embedder import Embedder, build_embedder
from .evidence import classify_evidence_type
from .index import INDEX_DIR_DEFAULT, VectorIndex
from .keyword import KeywordIndex
from .question_analysis import (PlanQuery, QuestionAnalysis, analyze_question,
                                plan_queries)


def _add_ms(timings: dict | None, key: str, started: float) -> None:
    """Accumulate a stage duration; callers that do not ask for timings pay nothing."""
    if timings is not None:
        timings[key] = round(timings.get(key, 0.0)
                             + (time.perf_counter() - started) * 1000, 1)

DEFAULT_RRF_K = 60
DEFAULT_CANDIDATE_K = 40

# Stage 2 retrieval-planning defaults.  Kept here so the retriever is usable
# on its own (tests, scripts); the pipeline passes the config-driven values.
DEFAULT_EVIDENCE_BUDGET = 8
DEFAULT_MAX_SUBQUESTIONS = 3
DEFAULT_MAX_QUERIES = 6
DEFAULT_VARIANT_WEIGHT = 0.35
DEFAULT_NEIGHBOR_LIMIT = 2
DEFAULT_NEIGHBOR_ANCHORS = 2
DEFAULT_NEIGHBOR_FACTOR = 0.35
DEFAULT_MAX_TOKENS = 4000

# Retrieval roles that restate the question's intent in the manual's own
# phrasing rather than appending qualifier vocabulary.  Their best passage
# gets a guaranteed direct slot in the evidence set (see search_plan).
_GUARANTEED_ROLES = ("determination",)


@dataclass
class SearchResult:
    chunk: dict
    score: float                    # fused RRF score (higher is better)
    semantic_rank: int | None       # 1-based rank in FAISS results, None if absent
    keyword_rank: int | None        # 1-based rank in BM25 results, None if absent
    semantic_score: float | None = None  # raw cosine similarity (relevance floor checks)
    chunk_index: int = 0            # row index in the index (stable merge key)
    # Stage 2 plan provenance.  ``score`` stays the original single-query RRF
    # score; ``plan_score`` is the weighted sum used to order merged queries.
    retrieval_query: str | None = None
    retrieval_role: str | None = None      # original|subquestion|condition|...
    plan_score: float | None = None
    matched_queries: tuple[str, ...] = ()
    matched_roles: tuple[str, ...] = ()
    # Scores/ranks contributed by the original question and its subquestions
    # only.  The Stage 1 relevance floor uses these, so a low-weight variant or
    # a neighbour can never lift an otherwise unsupported question over it.
    primary_semantic_score: float | None = None
    primary_semantic_rank: int | None = None
    primary_keyword_rank: int | None = None
    expansion: bool = False                # True for a neighbour passage
    neighbor_of: str | None = None
    related_chunk_ids: tuple[str, ...] = ()

    @property
    def chunk_id(self) -> str:
        return self.chunk["chunk_id"]


@dataclass
class RetrievalPlan:
    """Result of :meth:`Retriever.search_plan` with provenance intact."""

    query: str
    analysis: QuestionAnalysis
    queries: tuple[PlanQuery, ...]
    results: list[SearchResult]
    direct_results: list[SearchResult]
    floor_results: list[SearchResult]
    evidence_budget: int
    timings: dict


def rrf_fuse(
    semantic: list[tuple[int, float]],
    keyword: list[tuple[int, float]],
    semantic_weight: float = 0.5,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[tuple[int, float]]:
    """Fuse two ranked lists into (row_index, fused_score), best first."""
    if not 0.0 <= semantic_weight <= 1.0:
        raise ValueError(f"semantic_weight must be in [0, 1], got {semantic_weight}")
    scores: dict[int, float] = {}
    kw_weight = 1.0 - semantic_weight
    for rank, (idx, _) in enumerate(semantic, start=1):
        scores[idx] = scores.get(idx, 0.0) + semantic_weight / (rrf_k + rank)
    for rank, (idx, _) in enumerate(keyword, start=1):
        scores[idx] = scores.get(idx, 0.0) + kw_weight / (rrf_k + rank)
    # Deterministic: fused score desc, then row index asc.
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class Retriever:
    """Loads the persisted indexes and answers queries with hybrid search."""

    def __init__(self, vindex: VectorIndex, kindex: KeywordIndex, embedder: Embedder):
        if len(kindex) != vindex.ntotal:
            raise ValueError(
                f"keyword index ({len(kindex)}) and vector index ({vindex.ntotal}) "
                "cover different chunk sets — rebuild with scripts/build_index.py"
            )
        self.vindex = vindex
        self.kindex = kindex
        self.embedder = embedder
        # Acronyms the corpus itself defines, used to expand a query like
        # "what is FSU" with the manual's own expansion ("First Stage Unit").
        self.abbreviations = AbbreviationIndex.from_rows(vindex.rows)
        # Built lazily on the first plan request: adjacency is metadata, not a
        # ranking signal, so ordinary search() never pays for it.
        self._neighbor_cache: dict[int, dict[str, int | None]] | None = None

    @classmethod
    def load(cls, index_dir: str | Path = INDEX_DIR_DEFAULT,
             verify_sources: bool = True,
             embedder: Embedder | None = None) -> "Retriever":
        """Load persisted indexes. `embedder` overrides the model recorded in
        index metadata (tests, or config-driven swaps in M4)."""
        vindex = VectorIndex.load(index_dir, verify_sources=verify_sources)
        kindex = KeywordIndex.load(index_dir)
        return cls(vindex, kindex, embedder or build_embedder(vindex.model_name))

    @property
    def surveys(self) -> list[str]:
        return [s["survey_id"] for s in self.vindex.sources]

    def _allowed(self, survey_id: str | None) -> set[int] | None:
        if survey_id is None:
            return None
        known = self.surveys
        if survey_id not in known:
            raise ValueError(f"unknown survey_id {survey_id!r}; known: {known}")
        return {i for i, r in enumerate(self.vindex.rows) if r["survey_id"] == survey_id}

    def search(
        self,
        query: str,
        survey_id: str | None = None,
        top_k: int = 5,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        semantic_weight: float = 0.5,
    ) -> list[SearchResult]:
        """Compatibility wrapper; see :meth:`search_with_timings`."""
        return self.search_with_timings(
            query, survey_id=survey_id, top_k=top_k,
            candidate_k=candidate_k, semantic_weight=semantic_weight,
        )[0]

    def search_with_timings(
        self,
        query: str,
        survey_id: str | None = None,
        top_k: int = 5,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        semantic_weight: float = 0.5,
    ) -> tuple[list[SearchResult], dict]:
        """Top-k chunks plus a millisecond breakdown of every retrieval stage.

        The breakdown is additive measurement only: callers that need just the
        results keep using :meth:`search`. A question that names an acronym the
        manual defines is searched for with that expansion too ("What is FSU"
        -> "What is FSU First Stage Unit"), so embedding/FAISS/BM25/merge times
        are accumulated over all variants and ``variants`` records how many.
        """
        started_all = time.perf_counter()
        timings: dict = {
            "variants": 0,
            "allowed_set_ms": 0.0,
            "abbreviation_lookup_ms": 0.0,
            "query_embedding_ms": 0.0,
            "faiss_ms": 0.0,
            "bm25_ms": 0.0,
            "allowed_filter_ms": 0.0,
            "rrf_ms": 0.0,
            "result_build_ms": 0.0,
            "merge_sort_ms": 0.0,
        }
        query = query.strip()
        if not query:
            raise ValueError("empty query")

        t = time.perf_counter()
        allowed = self._allowed(survey_id)
        _add_ms(timings, "allowed_set_ms", t)

        t = time.perf_counter()
        expansions = self.abbreviations.expansions_for(query, survey_id)
        _add_ms(timings, "abbreviation_lookup_ms", t)

        variants = [query]
        for expansion in expansions:
            variants.append(f"{query} {expansion}")
        timings["variants"] = len(variants)

        merged: dict[int, SearchResult] = {}
        for variant in variants:
            for result in self._search_variant(variant, allowed, survey_id, candidate_k,
                                              semantic_weight, timings):
                current = merged.get(result.chunk_index)
                if current is None or result.score > current.score:
                    merged[result.chunk_index] = result

        t = time.perf_counter()
        results = sorted(merged.values(),
                         key=lambda r: (-r.score, r.chunk_index))[:top_k]
        _add_ms(timings, "merge_sort_ms", t)
        timings["total_ms"] = round((time.perf_counter() - started_all) * 1000, 1)
        return results, timings

    def chunk_by_id(self, chunk_id: str) -> dict | None:
        """The indexed chunk with this id, if the corpus has it."""
        for row in self.vindex.rows:
            if row.get("chunk_id") == chunk_id:
                return row
        return None

    def chunk_result(self, chunk_id: str, query: str | None = None) -> SearchResult | None:
        """A search result for one specific chunk.

        Used to make sure the passage that *defines* a term is part of the
        evidence even when the query did not rank it highly. The score is the
        real cosine similarity against the query, so the citation stays
        honest.
        """
        for i, row in enumerate(self.vindex.rows):
            if row.get("chunk_id") != chunk_id:
                continue
            score = 0.0
            if query:
                qvec = self.embedder.encode([query])[0]
                score = self.vindex.score_of(i, qvec)
            return SearchResult(chunk=row, score=score, semantic_rank=None,
                                keyword_rank=None, semantic_score=score or None,
                                chunk_index=i)
        return None

    # ------------------------------------------------------ Stage 2 planning

    def neighbors(self, chunk_index: int) -> dict[str, int | None]:
        """Adjacent rows in the same survey/document/version/chapter.

        Adjacency is structural metadata, not a relevance judgement.  Crossing
        a chapter, document or version boundary is never allowed, so a
        neighbour can never pull in a different manual or a conflicting
        version.
        """
        return dict(self._neighbor_map().get(
            chunk_index, {"prev": None, "next": None}))

    def _neighbor_map(self) -> dict[int, dict[str, int | None]]:
        if self._neighbor_cache is not None:
            return self._neighbor_cache
        groups: dict[tuple, list[int]] = {}
        for i, row in enumerate(self.vindex.rows):
            key = (row.get("survey_id"), row.get("document_id"),
                   row.get("version"), row.get("chapter") or "")
            groups.setdefault(key, []).append(i)
        mapping: dict[int, dict[str, int | None]] = {}
        for indices in groups.values():
            for pos, index in enumerate(indices):
                mapping[index] = {
                    "prev": indices[pos - 1] if pos > 0 else None,
                    "next": (indices[pos + 1]
                             if pos + 1 < len(indices) else None),
                }
        self._neighbor_cache = mapping
        return mapping

    @staticmethod
    def _estimated_tokens(chunks) -> float:
        """Cheap prompt-budget estimate: characters / 4, no tokenizer load."""
        return sum(len(str(c.get("body") or "")) for c in chunks) / 4.0

    @staticmethod
    def _has_forward_reference(chunk: dict) -> bool:
        """True when the passage explicitly points at surrounding text."""
        text = str(chunk.get("body") or "").lower()
        return any(cue in text for cue in (
            "as follows", "following procedure", "following steps",
            "reasons mentioned above", "mentioned above", "the following"))

    def search_plan(
        self,
        query: str,
        survey_id: str | None = None,
        top_k: int = 5,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        semantic_weight: float = 0.5,
        evidence_budget: int = DEFAULT_EVIDENCE_BUDGET,
        max_subquestions: int = DEFAULT_MAX_SUBQUESTIONS,
        max_queries: int = DEFAULT_MAX_QUERIES,
        variant_weight: float = DEFAULT_VARIANT_WEIGHT,
        neighbor_limit: int = DEFAULT_NEIGHBOR_LIMIT,
        neighbor_anchors: int = DEFAULT_NEIGHBOR_ANCHORS,
        neighbor_factor: float = DEFAULT_NEIGHBOR_FACTOR,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> RetrievalPlan:
        """Retrieve for the original question plus justified additions.

        The existing :meth:`search` contract is untouched.  This path:

        * runs every query with the same survey filter;
        * fuses query results with the plan weight (original dominates);
        * deduplicates by chunk row, preserving the original RRF score and
          ranks from the best-contributing query;
        * expands only structurally adjacent chunks, with a discounted score,
          and only when the question or anchor text justifies it;
        * respects a chunk and token budget.

        Stage 1's relevance floor must use ``floor_results`` (original and
        subquestion matches), never the discounted neighbours or low-weight
        variants.
        """
        started_all = time.perf_counter()
        query = query.strip()
        if not query:
            raise ValueError("empty query")

        timings: dict = {
            "variants": 0,
            "allowed_set_ms": 0.0,
            "abbreviation_lookup_ms": 0.0,
            "query_embedding_ms": 0.0,
            "faiss_ms": 0.0,
            "bm25_ms": 0.0,
            "allowed_filter_ms": 0.0,
            "rrf_ms": 0.0,
            "result_build_ms": 0.0,
            "merge_sort_ms": 0.0,
        }

        t = time.perf_counter()
        allowed = self._allowed(survey_id)
        _add_ms(timings, "allowed_set_ms", t)

        analysis = analyze_question(query)
        planned = plan_queries(
            analysis,
            variant_weight=variant_weight,
            max_subquestions=max_subquestions,
            max_queries=max_queries,
        )

        # Expand acronyms per planned query, then deduplicate identical query
        # strings so a repeated expansion is not embedded twice.
        t = time.perf_counter()
        specs: list[tuple[str, str, float]] = []
        seen_specs: dict[str, int] = {}
        for planned_query in planned:
            expansions = self.abbreviations.expansions_for(
                planned_query.text, survey_id)
            texts = [planned_query.text]
            texts.extend(f"{planned_query.text} {e}" for e in expansions)
            for text in texts:
                key = " ".join(text.lower().split())
                if key in seen_specs:
                    pos = seen_specs[key]
                    if planned_query.weight > specs[pos][2]:
                        specs[pos] = (specs[pos][0], specs[pos][1],
                                      planned_query.weight)
                    continue
                seen_specs[key] = len(specs)
                specs.append((text, planned_query.role, planned_query.weight))
        specs = specs[:max(1, max_queries)]
        _add_ms(timings, "abbreviation_lookup_ms", t)
        timings["variants"] = len(specs)

        acc: dict[int, dict] = {}
        raw_hits = 0
        # Rank-1 hit of each intent-restating variant query; results arrive in
        # ranked order, so the first hit seen for the role is its own top pick.
        role_top: dict[str, int] = {}
        for text, role, weight in specs:
            for result in self._search_variant(
                    text, allowed, survey_id, candidate_k, semantic_weight,
                    timings):
                raw_hits += 1
                if role in _GUARANTEED_ROLES and role not in role_top:
                    role_top[role] = result.chunk_index
                contribution = weight * result.score
                slot = acc.get(result.chunk_index)
                if slot is None:
                    slot = {
                        "best": result,
                        "best_contribution": contribution,
                        "best_query": text,
                        "best_role": role,
                        "plan_score": contribution,
                        "queries": [text],
                        "roles": [role],
                        "primary_semantic_score": None,
                        "primary_semantic_rank": None,
                        "primary_keyword_rank": None,
                    }
                    acc[result.chunk_index] = slot
                else:
                    slot["plan_score"] += contribution
                    if text not in slot["queries"]:
                        slot["queries"].append(text)
                    if role not in slot["roles"]:
                        slot["roles"].append(role)
                    if contribution > slot["best_contribution"]:
                        slot["best_contribution"] = contribution
                        slot["best"] = result
                        slot["best_query"] = text
                        slot["best_role"] = role

                if role in ("original", "subquestion"):
                    if result.semantic_score is not None:
                        current = slot["primary_semantic_score"]
                        slot["primary_semantic_score"] = (
                            result.semantic_score if current is None
                            else max(current, result.semantic_score))
                    if result.semantic_rank is not None:
                        current = slot["primary_semantic_rank"]
                        slot["primary_semantic_rank"] = (
                            result.semantic_rank if current is None
                            else min(current, result.semantic_rank))
                    if result.keyword_rank is not None:
                        current = slot["primary_keyword_rank"]
                        slot["primary_keyword_rank"] = (
                            result.keyword_rank if current is None
                            else min(current, result.keyword_rank))

        t = time.perf_counter()
        merged: list[SearchResult] = []
        for slot in acc.values():
            result = slot["best"]
            result.plan_score = round(slot["plan_score"], 8)
            result.retrieval_query = slot["best_query"]
            result.retrieval_role = slot["best_role"]
            result.matched_queries = tuple(slot["queries"])
            result.matched_roles = tuple(slot["roles"])
            result.primary_semantic_score = slot["primary_semantic_score"]
            result.primary_semantic_rank = slot["primary_semantic_rank"]
            result.primary_keyword_rank = slot["primary_keyword_rank"]
            merged.append(result)
        merged.sort(key=lambda r: (-(r.plan_score or 0.0), r.chunk_index))
        _add_ms(timings, "merge_sort_ms", t)

        unique = len(merged)
        duplicate_rate = (round(1.0 - unique / raw_hits, 4)
                          if raw_hits else 0.0)

        # Budget: never silently return fewer than the caller's top_k direct
        # passages, but do not let a multi-part plan inflate the evidence set
        # without bound.
        budget = max(int(top_k), int(evidence_budget))
        has_extra = bool(analysis.subquestions or analysis.variants)
        neighbor_reserve = (min(int(neighbor_limit), max(0, budget - int(top_k)))
                            if has_extra else 0)
        direct_limit = int(top_k)
        if has_extra:
            direct_limit = min(
                budget - neighbor_reserve,
                max(int(top_k), int(top_k) + len(analysis.subquestions)),
            )
        direct_limit = max(direct_limit, min(int(top_k), len(merged)))

        # An intent-restating variant ("determination of X") ranks the
        # manual's own rule paragraph first, but a single weighted
        # contribution rarely outranks the original wording counted twice
        # (original + qualifier variant).  The best passage of such a variant
        # therefore earns one guaranteed direct slot before score-based
        # filling; without it the operative rule never enters the evidence
        # set (measured on ASISSE-05, where section 13.6 was absent).
        guaranteed: list[SearchResult] = []
        by_index = {result.chunk_index: result for result in merged}
        for role, index in role_top.items():
            result = by_index.get(index)
            if result is not None:
                guaranteed.append(result)

        kept: list[SearchResult] = []
        selected: set[int] = set()
        mandatory = min(int(top_k), len(merged))
        # Evidence is presented in plan-score order, not selection order.
        order = {result.chunk_index: i for i, result in enumerate(merged)}
        # A guaranteed passage that already lands inside the score-based top
        # needs no extra room; one below it earns a slot beyond direct_limit,
        # so the guarantee adds the rule paragraph without displacing the
        # original query's own leaders.  Neighbour expansion still respects
        # the overall budget.
        limit = direct_limit + sum(
            1 for result in guaranteed
            if order[result.chunk_index] >= direct_limit)

        def _fits(result: SearchResult) -> bool:
            return (len(kept) < mandatory or
                    self._estimated_tokens(
                        [r.chunk for r in kept] + [result.chunk]) <= max_tokens)

        for result in guaranteed:
            if len(kept) >= limit:
                break
            if result.chunk_index in selected or not _fits(result):
                continue
            selected.add(result.chunk_index)
            kept.append(result)
        for result in merged:
            if len(kept) >= limit:
                break
            if result.chunk_index in selected or not _fits(result):
                continue
            selected.add(result.chunk_index)
            kept.append(result)
        kept.sort(key=lambda r: order[r.chunk_index])
        direct_results = kept

        floor_results = [
            r for r in direct_results
            if any(role in ("original", "subquestion")
                   for role in r.matched_roles)
        ] or list(direct_results)

        # Neighbour expansion is justified, not arbitrary.  A neighbour is only
        # eligible when:
        #   * the question carries a qualifier and the adjacent passage is
        #     itself a condition/exception/exclusion (the continuation of a
        #     rule), or
        #   * the anchor explicitly points forward ("as follows", "mentioned
        #     above") and the adjacent passage is the next one.
        # This keeps a scope question's exclusion list reachable even when the
        # qualifier chunk sits below the first two direct results, without
        # padding every answer with unrelated context.
        qualifier_types = {"condition", "exception", "exclusion"}
        question_qualifier = bool(
            analysis.conditions or analysis.exceptions
            or analysis.scope_terms or analysis.subquestions)

        candidates: list[tuple[float, int, SearchResult, str]] = []
        seen = {r.chunk_index for r in direct_results}
        # Inspect a bounded anchor pool: neighbour_anchors caps how far down
        # the direct ranking we look, not how many neighbours we keep.
        for anchor in direct_results[:max(1, neighbor_anchors * 4)]:
            forward = self._has_forward_reference(anchor.chunk)
            for side in ("prev", "next"):
                index = self.neighbors(anchor.chunk_index).get(side)
                if index is None or index in seen:
                    continue
                row = self.vindex.rows[index]
                if str(row.get("kind") or "").lower() in (
                        "chapter", "image_page"):
                    continue
                is_qualifier = classify_evidence_type(row)[0] in qualifier_types
                forward_step = forward and side == "next"
                if question_qualifier:
                    if not (is_qualifier or forward_step):
                        continue
                elif not forward_step:
                    continue
                priority = anchor.plan_score or anchor.score or 0.0
                if is_qualifier and question_qualifier:
                    priority *= 1.5      # prefer the qualifying continuation
                if forward_step:
                    priority *= 1.25
                candidates.append((priority, index, anchor, side))
        candidates.sort(key=lambda c: (-c[0], c[1]))

        neighbors: list[SearchResult] = []
        max_neighbors = min(int(neighbor_limit),
                            max(0, budget - len(direct_results)))
        if max_neighbors > 0 and candidates:
            qvec = self.embedder.encode([query])[0]
            chosen: set[int] = set()
            for priority, index, anchor, side in candidates:
                if len(neighbors) >= max_neighbors:
                    break
                if index in chosen:
                    continue
                row = self.vindex.rows[index]
                if neighbors and self._estimated_tokens(
                        [r.chunk for r in direct_results]
                        + [r.chunk for r in neighbors] + [row]) > max_tokens:
                    continue
                neighbor = SearchResult(
                    chunk=row,
                    score=anchor.score * neighbor_factor,
                    semantic_rank=None,
                    keyword_rank=None,
                    semantic_score=self.vindex.score_of(index, qvec),
                    chunk_index=index,
                    retrieval_query=anchor.retrieval_query,
                    retrieval_role="neighbor",
                    plan_score=priority * neighbor_factor,
                    matched_queries=anchor.matched_queries,
                    matched_roles=("neighbor",),
                    expansion=True,
                    neighbor_of=anchor.chunk_id,
                    related_chunk_ids=(anchor.chunk_id,),
                )
                neighbors.append(neighbor)
                chosen.add(index)
                anchor.related_chunk_ids = tuple(dict.fromkeys(
                    (*anchor.related_chunk_ids, neighbor.chunk_id)))
            neighbors.sort(key=lambda r: (-(r.plan_score or 0.0),
                                          r.chunk_index))

        # Direct matches always come before discounted neighbours, so an
        # expansion can add context but cannot overwhelm the direct ranking.
        results = list(direct_results) + neighbors

        timings["plan_queries"] = len(specs)
        timings["subquestions"] = len(analysis.subquestions)
        timings["query_variants"] = len(analysis.variants)
        timings["raw_candidates"] = raw_hits
        timings["unique_candidates"] = unique
        timings["duplicate_rate"] = duplicate_rate
        timings["direct"] = len(direct_results)
        timings["neighbors"] = len(neighbors)
        timings["evidence_budget"] = budget
        timings["floor_candidates"] = len(floor_results)
        timings["total_ms"] = round((time.perf_counter() - started_all) * 1000, 1)

        return RetrievalPlan(
            query=query,
            analysis=analysis,
            queries=planned,
            results=results,
            direct_results=direct_results,
            floor_results=floor_results,
            evidence_budget=budget,
            timings=timings,
        )

    def _search_variant(
        self,
        query: str,
        allowed: set[int] | None,
        survey_id: str | None,
        candidate_k: int,
        semantic_weight: float,
        timings: dict | None = None,
    ) -> list[SearchResult]:
        """Rank chunks for one query variant (semantic + keyword, RRF fused)."""
        t = time.perf_counter()
        qvec = self.embedder.encode([query])[0]
        _add_ms(timings, "query_embedding_ms", t)

        t = time.perf_counter()
        semantic_raw = self.vindex.search(
            qvec, top_k=candidate_k, survey_id=survey_id
        )
        _add_ms(timings, "faiss_ms", t)

        t = time.perf_counter()
        keyword_raw = self.kindex.search(query, top_k=candidate_k, allowed=allowed)
        _add_ms(timings, "bm25_ms", t)

        t = time.perf_counter()
        semantic = semantic_raw
        _add_ms(timings, "allowed_filter_ms", t)

        t = time.perf_counter()
        fused = rrf_fuse(semantic, keyword_raw, semantic_weight=semantic_weight)
        sem_rank = {i: r for r, (i, _) in enumerate(semantic, start=1)}
        sem_score = {i: s for i, s in semantic}
        kw_rank = {i: r for r, (i, _) in enumerate(keyword_raw, start=1)}
        _add_ms(timings, "rrf_ms", t)

        t = time.perf_counter()
        results = [
            SearchResult(
                chunk=self.vindex.rows[i],
                score=score,
                semantic_rank=sem_rank.get(i),
                keyword_rank=kw_rank.get(i),
                semantic_score=sem_score.get(i),
                chunk_index=i,
            )
            for i, score in fused
        ]
        _add_ms(timings, "result_build_ms", t)
        return results
