"""Compare the Python functions with their counterparts proved in lean/.

The proofs are about the Lean versions. These tests run both on the same
inputs, so a difference in the Python shows up here. They need Lean's `lake`
and are skipped without it, unless RDKIT_RAG_REQUIRE_LEAN is set (as in CI).
"""

import itertools
import json
import os
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from rdkit_rag import answering
from rdkit_rag.chunker import _line_chunks
from rdkit_rag.citations import CitationStatus, check_citations
from rdkit_rag.evaluation import Target, first_relevant_rank
from rdkit_rag.keyword import reciprocal_rank_fusion
from rdkit_rag.models import Chunk
from rdkit_rag.ontology import (
    ACYCLIC,
    Concept,
    ConceptMatch,
    closure,
    load_ontology,
    without_dominated,
)
from rdkit_rag.rdf import literal
from rdkit_rag.retriever import SearchResult

LEAN = Path(__file__).parent.parent / "lean"


@pytest.fixture(scope="module")
def lean():
    if shutil.which("lake") is None:
        if os.getenv("RDKIT_RAG_REQUIRE_LEAN"):
            pytest.fail("Lean's `lake` is not installed")
        pytest.skip("Lean's `lake` is not installed")
    # Building checks the proofs.
    built = subprocess.run(["lake", "build"], cwd=LEAN, capture_output=True, text=True)
    assert built.returncode == 0, built.stdout + built.stderr

    def run(fn, cases):
        lines = "".join(json.dumps({"fn": fn, "args": args}) + "\n" for args in cases)
        done = subprocess.run(
            [LEAN / ".lake/build/bin/rdkit-rag-reference"],
            input=lines,
            capture_output=True,
            encoding="utf-8",
        )
        assert done.returncode == 0, done.stderr
        # Not splitlines(): it also splits at characters like U+2028.
        results = [json.loads(line) for line in done.stdout.split("\n") if line]
        assert len(results) == len(cases)
        return results

    return run


def _chunk(content="", symbol=None, start=1, end=1):
    return Chunk(
        id="f.cpp",
        file_path="f.cpp",
        language="C++",
        symbol_name=symbol,
        start_line=start,
        end_line=end,
        content=content,
    )


def test_escape(lean):
    rng = random.Random(0)
    texts = ["".join(rng.choices('ab\\"\n\r\tnrt é😀 ', k=rng.randrange(12))) for _ in range(500)]
    for c in load_ontology().concepts.values():
        texts += [*c.names, c.definition]
    assert [literal(t) for t in texts] == [f'"{r}"' for r in lean("escape", [[t] for t in texts])]


def test_closure(lean):
    rng = random.Random(1)
    cases = []
    for _ in range(300):
        nodes = [str(n) for n in range(rng.randrange(1, 8))]
        edges = {n: rng.choices(nodes, k=rng.randrange(3)) for n in nodes}
        cases += [(edges, n) for n in nodes]
    ontology = load_ontology()
    cases += [(ontology.edges(r), c) for r in ACYCLIC for c in ontology.concepts]
    results = lean("closure", [[[[k, list(v)] for k, v in e.items()], n] for e, n in cases])
    for (edges, node), expected in zip(cases, results, strict=True):
        assert closure(edges, node) == set(expected)


def test_line_chunks(lean):
    # Lean counts lines from 1 and has no negative numbers.
    cases = [[1, n, size, overlap] for n in range(25) for size in range(9) for overlap in range(9)]
    for (_, n, size, overlap), expected in zip(cases, lean("line_chunks", cases), strict=True):
        chunks = _line_chunks([""] * n, 0, n - 1, None, size, overlap)
        assert [[c["start_line"], c["end_line"]] for c in chunks] == expected


def test_reciprocal_rank_fusion(lean):
    rng = random.Random(2)
    cases = [
        [60, [rng.sample(range(n), rng.randrange(n + 1)) for _ in range(rng.randrange(5))]]
        for n in range(1, 40)
        for _ in range(25)
    ]
    # Every way three rankings can order three chunks: full of exact ties.
    orders = [list(p) for p in itertools.permutations(range(3))]
    cases += [[60, list(rankings)] for rankings in itertools.product(orders, repeat=3)]
    # Chunks 0 and 1 have the same three ranks in a different order: an exact
    # tie, which adding floats one by one can break by rounding.
    for ranks in itertools.combinations(range(1, 9), 3):
        a, b, c = ranks
        rankings = []
        for rank0, rank1 in ((a, b), (b, c), (c, a)):
            ranking = list(range(2, 10))
            for rank, chunk in sorted([(rank0, 0), (rank1, 1)]):
                ranking.insert(rank - 1, chunk)
            rankings.append(ranking)
        cases += [[60, rankings], [60, rankings[::-1]]]
    for (k, rankings), expected in zip(cases, lean("fuse", cases), strict=True):
        assert [i for i, _ in reciprocal_rank_fusion(rankings, k)] == expected, rankings


def test_without_dominated(lean):
    subsets = [s for n in range(4) for s in itertools.combinations("abc", n)]
    cases = [c for n in range(4) for c in itertools.product(subsets, repeat=n)]
    concept = Concept("x", "entity", "x", "x")
    for case, expected in zip(cases, lean("without_dominated", [[c] for c in cases]), strict=True):
        kept = without_dominated([ConceptMatch(concept, frozenset(words)) for words in case])
        assert [sorted(m.words) for m in kept] == expected


def test_first_relevant_rank(lean):
    cases = [list(c) for n in range(7) for c in itertools.product([False, True], repeat=n)]
    for case, expected in zip(cases, lean("first_rank", [[c] for c in cases]), strict=True):
        chunks = [_chunk(symbol="wanted" if relevant else "other") for relevant in case]
        assert first_relevant_rank(chunks, (Target("f.cpp", "wanted"),)) == expected


def test_citation_overlap(lean):
    ranges = [(s, e) for s in range(1, 7) for e in range(s, 7)]
    cases = [[*cited, *shown] for cited in ranges for shown in ranges]
    for (s1, e1, s2, e2), expected in zip(cases, lean("overlaps", cases), strict=True):
        [found] = check_citations(f"See `f.cpp:{s1}-{e1}`.", [_chunk(start=s2, end=e2)])
        assert (found.status is CitationStatus.SUPPORTED) == expected


def test_shortened(lean, monkeypatch):
    # A block's length is its number of lines, so the budget is the limit.
    monkeypatch.setattr(
        answering, "_format_block", lambda _, r: "x" * (r.chunk.content.count("\n") + 1)
    )
    cases = [[limit, lines] for limit in range(12) for lines in range(1, 12)]
    for (limit, lines), expected in zip(cases, lean("largest", cases), strict=True):
        result = SearchResult(_chunk("\n" * (lines - 1), end=lines), 1.0)
        cut = answering._shortened(1, result, limit)
        assert (cut.chunk.content.count("\n") + 1 if cut else 0) == expected
