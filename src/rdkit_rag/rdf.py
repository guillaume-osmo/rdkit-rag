"""Write the ontology, and optionally the indexed code, as RDF (Turtle).

The concepts are SKOS concepts with OWL classes and properties defined in
data/schema.ttl, so Protégé, triple stores and SPARQL engines can read them.
No RDF library is needed to write Turtle; the tests read the output back with
one and check that nothing was lost.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from importlib.resources import files
from urllib.parse import quote

from .evaluation import Target
from .keyword import is_test_path
from .linking import DefinitionIndex, is_describing
from .models import Chunk
from .ontology import VOCABULARIES, Ontology
from .usage import UsageIndex

BASE = "https://github.com/rezabagher/rdkit-rag/ontology"

# Turtle predicates of the relations and matches in ontology.toml.
PREDICATES = {
    "broader": "skos:broader",
    "part_of": "rr:partOf",
    "requires": "rr:requires",
    "input": "rr:hasInput",
    "output": "rr:hasOutput",
    "related": "skos:related",
    "close_match": "skos:closeMatch",
    "related_match": "skos:relatedMatch",
}

_ESCAPES = {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def literal(text: str) -> str:
    """A Turtle string. (Proved reversible in lean/RdkitRag/Escape.lean.)"""
    return '"' + "".join(_ESCAPES.get(c, c) for c in text) + '"'


def _iri(kind: str, *parts: str) -> str:
    return f"<{BASE}/{kind}/" + "#".join(quote(p, safe="/") for p in parts) + ">"


def location_iri(target: Target) -> str:
    parts = (target.file, target.symbol) if target.symbol else (target.file,)
    return _iri("code", *parts)


def _statement(subject: str, pairs: Iterable[tuple[str, str]]) -> str:
    return subject + " " + " ;\n    ".join(f"{p} {o}" for p, o in pairs) + " .\n"


def _location(target: Target) -> str:
    pairs = [("a", "rr:CodeLocation"), ("rr:path", literal(target.file))]
    if target.symbol:
        pairs.append(("rr:symbol", literal(target.symbol)))
        pairs.append(("rr:inFile", location_iri(Target(target.file))))
    return _statement(location_iri(target), pairs)


def ontology_to_turtle(ontology: Ontology) -> Iterator[str]:
    yield (files("rdkit_rag") / "data" / "schema.ttl").read_text(encoding="utf-8")
    yield f"\nrr:scheme owl:versionInfo {literal(ontology.version)} .\n"
    locations: dict[Target, None] = {}
    for c in ontology.concepts.values():
        pairs = [
            ("a", f"rr:{c.kind.capitalize()}"),
            ("skos:inScheme", "rr:scheme"),
            ("skos:prefLabel", f"{literal(c.label)}@en"),
            *(("skos:altLabel", f"{literal(s)}@en") for s in c.synonyms),
            ("skos:definition", f"{literal(c.definition)}@en"),
        ]
        if not c.broader:
            pairs.append(("skos:topConceptOf", "rr:scheme"))
        pairs += [("rr:apiName", literal(name)) for name in c.api]
        for field, predicate in PREDICATES.items():
            for value in getattr(c, field):
                if field.endswith("_match"):
                    prefix, _, local = value.partition(":")
                    pairs.append((predicate, f"<{VOCABULARIES[prefix]}{local}>"))
                else:
                    pairs.append((predicate, f"concept:{value}"))
        for target in c.code:
            pairs.append(("rr:implementedBy", location_iri(target)))
            # The file itself too, as the object of rr:inFile.
            locations[target] = locations[Target(target.file)] = None
        yield "\n" + _statement(f"concept:{c.id}", pairs)
    for target in locations:
        yield _location(target)


def code_to_turtle(
    chunks: list[Chunk], definitions: DefinitionIndex, usage: UsageIndex | None = None
) -> Iterator[str]:
    """Every function and class in the index, the Python names bound to them,
    the documentation and tests that mention them, and the RDKit code and
    concepts that projects use."""
    targets = [Target(c.file_path, c.symbol_name) for c in chunks]
    is_code = [not is_describing(c) and not is_test_path(c.file_path) for c in chunks]
    code = [t for t, wanted in zip(targets, is_code, strict=True) if wanted]
    for target in dict.fromkeys([*(Target(t.file) for t in code), *code]):
        yield _location(target)

    for name, i in sorted(definitions.bound.items()):
        iri = _iri("python", name)
        pairs = [("a", "rr:PythonName"), ("rdfs:label", literal(name))]
        yield _statement(iri, [*pairs, ("rr:bindsTo", location_iri(targets[i]))])
        if not is_code[i]:  # inline code in a header
            yield _location(targets[i])

    for i, chunk in enumerate(chunks):
        wrapped = definitions.wrapped(i)
        if wrapped is not None:
            yield _statement(
                location_iri(targets[i]), [("rr:wraps", location_iri(targets[wrapped]))]
            )
        if is_code[i]:
            continue
        found = {targets[d] for d in definitions.mentioned(i) if is_code[d]}
        if not found:
            continue
        predicate = "rr:exercises" if is_test_path(chunk.file_path) else "rr:documents"
        yield _statement(
            _iri("passage", chunk.file_path, f"L{chunk.start_line}-L{chunk.end_line}"),
            [
                ("a", "rr:Passage"),
                ("rr:path", literal(chunk.file_path)),
                ("rr:startLine", str(chunk.start_line)),
                ("rr:endLine", str(chunk.end_line)),
                *((predicate, iri) for iri in sorted(map(location_iri, found))),
            ],
        )

    for name in sorted({c.project for c in chunks if c.project is not None}):
        yield _statement(
            _iri("project", name), [("a", "rr:Project"), ("rdfs:label", literal(name))]
        )
    for i in usage.uses if usage else ():
        project = chunks[i].project
        assert usage is not None and project is not None
        used = {targets[t] for t in usage.uses[i].values() if t is not None}
        # Not stated above if it is a test, or RDKit code in a header.
        for target in (targets[i], *sorted(used, key=str)):
            yield _location(target)
        yield _statement(
            location_iri(targets[i]),
            [
                ("rr:inProject", _iri("project", project)),
                *(("rr:usesName", literal(name)) for name in usage.names(i)),
                *(("rr:uses", iri) for iri in sorted(map(location_iri, used))),
                *(("rr:usesConcept", f"concept:{c.id}") for c in usage.concepts(i)),
            ],
        )
