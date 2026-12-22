# Proofs

Lean 4 versions of rdkit-rag's core functions, with proofs. Core Lean only, no
mathlib. `lake build` checks every proof.

| Lean                        | Python                                 | Proved |
|-----------------------------|----------------------------------------|--------|
| `Fusion.fuse`               | `keyword.reciprocal_rank_fusion`       | returns exactly the chunks in some ranking, best score first, ties by index |
| `Closure.closure`           | `ontology.closure`                     | contains exactly what is reachable, so the cycle check is right |
| `Dominated.withoutDominated`| `ontology.without_dominated`           | whatever is dropped is covered by a match that is kept |
| `Escape.escape`             | `rdf.literal`                          | reading it back gives the original text |
| `Triples.toTriples`         | the statements of `rdf.ontology_to_turtle` | collecting them again gives the original ontology |
| `LineChunks.lineChunks`     | `chunker._line_chunks`                 | every line is in a chunk; chunks stay in range and within the size |
| `Search.firstRank`          | `evaluation.first_relevant_rank`       | the first relevant result, or none exists |
| `Search.overlaps`           | the overlap test in `citations.py`     | true exactly when a line is in both ranges |
| `Search.largest`            | `answering._shortened`                 | the largest number of lines that fits, if fewer lines always fit too |

The proofs are about the Lean versions, not the Python itself. The two are
connected by `tests/test_lean.py`, which runs both on the same inputs, every
small case where that is feasible and random ones otherwise. So the Python is
tested against a proved reference, not proved. `Triples` is a simplified model
without a Python counterpart to run; `tests/test_rdf.py` checks the real export
by reading it back with rdflib. `closure` takes a step limit in Lean and is
proved for searches that finish within it.

Install Lean with [elan](https://github.com/leanprover/elan), then run
`lake build` here, or `pytest` in the repository root.
