"""The semantic ontology: chemistry concepts, how they relate, and the code
that implements them.

Questions name concepts ("octanol-water partition coefficient"), code names
functions (`calcCrippenDescriptors`). The ontology (data/ontology.toml) states
the connection, so it can be read, checked and corrected, unlike an embedding.
It is used in three ways:

- hybrid search recognizes the concepts in a question and merges the code
  that implements them into the ranking (see retriever.py);
- results name the concepts their code implements;
- `rdkit-rag ontology export` writes it as RDF for other tools (see rdf.py).

Everything here is plain set and graph logic. The core functions have
counterparts in lean/, where their properties are proved, and tests compare
the two on the same inputs.
"""

from __future__ import annotations

import math
import re
import tomllib
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from functools import cached_property
from importlib.resources import files
from pathlib import Path
from typing import Any

from .evaluation import Target
from .keyword import stem
from .linking import is_header, is_wrapper
from .models import Chunk

KINDS = ("entity", "representation", "process", "property", "resource")

# Relation -> (kinds it may start from, kinds it may point to).
# None as the second item means "the same kind as the start".
_ANY = frozenset(KINDS)
RELATIONS: dict[str, tuple[frozenset[str], frozenset[str] | None]] = {
    "broader": (_ANY, None),
    "part_of": (_ANY, None),
    "requires": (
        frozenset({"process", "property"}),
        frozenset({"process", "property", "resource"}),
    ),
    "input": (frozenset({"process"}), frozenset({"entity", "representation"})),
    "output": (frozenset({"process"}), frozenset({"entity", "representation", "property"})),
    "related": (_ANY, _ANY),
}
# Relations that must not lead back to where they started.
ACYCLIC = ("broader", "part_of", "requires")

# Prefixes of the public ontologies that close_match and related_match may name.
VOCABULARIES = {
    "CHEMINF": "http://semanticscience.org/resource/CHEMINF_",
    "EDAM": "http://edamontology.org/",
}

# How many concepts of a question contribute code to the ranking.
MAX_CONCEPTS = 3
# ...and how specific they must be, relative to the most specific one.
FOCUS = 0.5
# A word used in the names of more than this share of the concepts
# ("molecule", "atom") doesn't identify a concept on its own.
COMMON = 0.05

_ID_RE = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
# A name, or the start of several: "fr_*".
_API_RE = re.compile(r"[A-Za-z_]\w*\*?")
_NAME_RE = re.compile(r"\b[A-Za-z_]\w*")
_WORD_RE = re.compile(r"[^\W_]+")
# Words that carry no meaning in a concept name or question. Much shorter than
# the keyword index's list: "file" or "set" matters in "mol file".
_FILLER = frozenset(
    """a an and are as at be by can do does for from get has have how i in into
    is it its of on or that the their this to was what when where which with
    you""".split()
)


class OntologyError(Exception):
    """The ontology file cannot be read as an ontology at all."""


@dataclass(frozen=True)
class Concept:
    id: str
    kind: str
    label: str
    definition: str
    synonyms: tuple[str, ...] = ()
    broader: tuple[str, ...] = ()
    part_of: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    input: tuple[str, ...] = ()
    output: tuple[str, ...] = ()
    related: tuple[str, ...] = ()
    code: tuple[Target, ...] = ()
    # Names in RDKit's Python or C++ API that give access to the concept.
    api: tuple[str, ...] = ()
    close_match: tuple[str, ...] = ()
    related_match: tuple[str, ...] = ()

    @property
    def names(self) -> tuple[str, ...]:
        return (self.label, *self.synonyms)


@dataclass(frozen=True)
class ConceptMatch:
    concept: Concept
    # The words of the question that named it (stemmed), or for a process
    # recognized by what goes in and comes out, the words naming those.
    words: frozenset[str]
    inferred: bool = False


def words(text: str) -> frozenset[str]:
    """The stemmed content words of a concept name or a question."""
    return frozenset(stem(w) for w in _WORD_RE.findall(text.lower()) if w not in _FILLER)


def closure(edges: Mapping[str, Iterable[str]], start: str) -> set[str]:
    """Everything reachable from start by one or more edges. Contains start
    itself exactly when start is on a cycle."""
    reached: set[str] = set()
    todo = list(edges.get(start, ()))
    while todo:
        node = todo.pop()
        if node not in reached:
            reached.add(node)
            todo.extend(edges.get(node, ()))
    return reached


def without_dominated(matches: list[ConceptMatch]) -> list[ConceptMatch]:
    """Drop matches whose words are a proper subset of another match's: a
    question about the "maximum common substructure" isn't about
    "substructure"."""
    return [m for m in matches if not any(m.words < other.words for other in matches)]


class Ontology:
    def __init__(self, concepts: Iterable[Concept], version: str = ""):
        self.version = version
        self.concepts: dict[str, Concept] = {}
        self._duplicates: list[str] = []
        for concept in concepts:
            if concept.id in self.concepts:
                self._duplicates.append(concept.id)
            self.concepts[concept.id] = concept

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Ontology):
            return NotImplemented
        return (self.version, self.concepts) == (other.version, other.concepts)

    __hash__ = None  # type: ignore[assignment]

    def edges(self, relation: str) -> dict[str, tuple[str, ...]]:
        return {c.id: getattr(c, relation) for c in self.concepts.values()}

    @cached_property
    def narrower(self) -> dict[str, list[str]]:
        """The inverse of broader."""
        inverse: dict[str, list[str]] = defaultdict(list)
        for concept in self.concepts.values():
            for parent in concept.broader:
                inverse[parent].append(concept.id)
        return dict(inverse)

    def ancestors(self, concept_id: str) -> set[str]:
        """All more general concepts, at any distance."""
        return closure(self.edges("broader"), concept_id)

    def related(self, concept_id: str) -> set[str]:
        """Related concepts, whichever side states the relation."""
        stated = set(self.concepts[concept_id].related)
        return stated | {c.id for c in self.concepts.values() if concept_id in c.related}

    # --- consistency --------------------------------------------------------

    def problems(self) -> list[str]:
        """Everything that makes the ontology inconsistent; empty if sound."""
        found = [f"{i}: defined more than once" for i in self._duplicates]
        names: dict[str, str] = {}
        for c in self.concepts.values():
            if not _ID_RE.fullmatch(c.id):
                found.append(f"{c.id}: ids are lower-case words joined by '-'")
            if c.kind not in KINDS:
                found.append(f"{c.id}: unknown kind {c.kind!r}")
                continue
            if not c.definition.strip():
                found.append(f"{c.id}: no definition")
            for name in c.names:
                if not words(name):
                    found.append(f"{c.id}: name {name!r} has no content words")
            for name in {n.lower() for n in c.names}:
                if names.setdefault(name, c.id) != c.id:
                    found.append(f"{c.id}: name {name!r} already belongs to {names[name]}")
            for name in c.api:
                if not _API_RE.fullmatch(name):
                    found.append(f"{c.id}: {name!r} is not an API name")
            if len(set(c.api)) != len(c.api):
                found.append(f"{c.id}: api lists a name twice")
            for term in c.close_match + c.related_match:
                prefix, _, local = term.partition(":")
                if prefix not in VOCABULARIES or not local:
                    found.append(f"{c.id}: match {term!r} is not in a known vocabulary")
            found += self._relation_problems(c)
        for relation in ACYCLIC:
            edges = self.edges(relation)
            for concept_id in self.concepts:
                if concept_id in closure(edges, concept_id):
                    found.append(f"{concept_id}: {relation} leads back to itself")
        return found

    def _relation_problems(self, c: Concept) -> list[str]:
        found = []
        for relation, (starts, ends) in RELATIONS.items():
            targets = getattr(c, relation)
            if targets and c.kind not in starts:
                found.append(f"{c.id}: a {c.kind} cannot have {relation!r}")
            if len(set(targets)) != len(targets):
                found.append(f"{c.id}: {relation} lists a concept twice")
            for target in targets:
                other = self.concepts.get(target)
                if other is None:
                    found.append(f"{c.id}: {relation} names unknown concept {target!r}")
                elif other.kind not in (ends or {c.kind}):
                    found.append(f"{c.id}: {relation} cannot point to {target} ({other.kind})")
        # An implied parent must not be stated too (it hides mistakes), and
        # "related" is for concepts the hierarchy doesn't connect already.
        for parent in c.broader:
            if any(parent in self.ancestors(p) for p in c.broader if p != parent):
                found.append(f"{c.id}: broader {parent} is already implied")
        for other_id in c.related:
            if other_id == c.id:
                found.append(f"{c.id}: related to itself")
            elif other_id in self.ancestors(c.id) or c.id in self.ancestors(other_id):
                found.append(f"{c.id}: related {other_id} is already in its hierarchy")
        return found

    @cached_property
    def _api(self) -> tuple[dict[str, list[Concept]], list[tuple[str, Concept]]]:
        exact: dict[str, list[Concept]] = defaultdict(list)
        prefixes = []
        for concept in self.concepts.values():
            for name in concept.api:
                if name.endswith("*"):
                    prefixes.append((name[:-1], concept))
                else:
                    exact[name].append(concept)
        return dict(exact), prefixes

    def api_concepts(self, name: str) -> list[Concept]:
        """The concepts a name of RDKit's API gives access to."""
        exact, prefixes = self._api
        return exact.get(name) or [c for prefix, c in prefixes if name.startswith(prefix)]

    def with_narrower(self, concept_id: str) -> set[str]:
        """The concept and all more specific ones, at any distance."""
        return {concept_id} | closure(self.narrower, concept_id)

    # --- recognizing concepts in a question ---------------------------------

    @cached_property
    def _names(self) -> list[tuple[str, frozenset[str]]]:
        return [(c.id, w) for c in self.concepts.values() for w in {words(n) for n in c.names}]

    @cached_property
    def _rarity(self) -> dict[str, float]:
        """How specific a word is: high for words that name few concepts."""
        counts = Counter(word for _, word in {(i, w) for i, name in self._names for w in name})
        return {w: math.log(1 + len(self.concepts) / n) for w, n in counts.items()}

    def match(self, question: str) -> list[ConceptMatch]:
        """The concepts a question names, most specific first.

        A name matches when the question contains all its words, in any
        order. A process also matches when the question names both something
        it takes in and something it produces ("a SMILES string ... a
        molecule")."""
        asked = words(question)
        best: dict[str, frozenset[str]] = {}
        for concept_id, name in self._names:
            if name <= asked and self._weight(name) > self._weight(best.get(concept_id, ())):
                best[concept_id] = name
        named = [ConceptMatch(self.concepts[i], w) for i, w in best.items()]

        inferred = []
        for c in self.concepts.values():
            sources = [best[i] for i in c.input if i in best]
            results = [best[o] for o in c.output if o in best and o not in c.input]
            if c.id not in best and sources and results:
                inferred.append(ConceptMatch(c, frozenset().union(*sources, *results), True))

        matches = without_dominated(named) + inferred
        return sorted(
            matches,
            key=lambda m: (
                m.concept.kind not in ("process", "property"),
                m.inferred,
                -self._weight(m.words),
                m.concept.id,
            ),
        )

    def focus(self, question: str) -> list[Concept]:
        """The few concepts the question is really about. Less specific ones
        ("a molecule") are left out when the question names a better one."""
        common = math.log(1 + 1 / COMMON)
        matches = [
            m for m in self.match(question) if any(self._rarity[w] > common for w in m.words)
        ]
        if not matches:
            return []
        enough = FOCUS * max(self._weight(m.words) for m in matches)
        return [m.concept for m in matches if self._weight(m.words) >= enough][:MAX_CONCEPTS]

    def _weight(self, name: Iterable[str]) -> float:
        # Summed in a fixed order: set order, and so rounding, varies by run.
        return sum(self._rarity[w] for w in sorted(name))

    def implementations(self, concept_id: str) -> list[Target]:
        """Where a concept is implemented. A concept without code of its own
        is implemented by its narrower concepts."""
        concept = self.concepts[concept_id]
        if concept.code:
            return list(concept.code)
        targets: list[Target] = []
        for child in self.narrower.get(concept_id, ()):
            targets += [t for t in self.implementations(child) if t not in targets]
        return targets


class ConceptIndex:
    """Connects the ontology to the chunks of an index."""

    def __init__(self, ontology: Ontology, chunks: list[Chunk]):
        self.ontology = ontology
        self._chunks = chunks
        self._by_file: dict[str, list[int]] = defaultdict(list)
        for i, chunk in enumerate(chunks):
            self._by_file[chunk.file_path].append(i)
        self._concepts: dict[int, list[Concept]] = defaultdict(list)
        for concept in ontology.concepts.values():
            for i in sorted({i for target in concept.code for i in self.chunks_of(target)}):
                self._concepts[i].append(concept)

    def chunks_of(self, target: Target) -> list[int]:
        found = self._by_file.get(target.file, ())
        return [i for i in found if target.matches(self._chunks[i])]

    def concepts(self, i: int) -> list[Concept]:
        """The concepts a chunk implements. Those that name its function come
        before those that name only its file."""
        chunk = self._chunks[i]
        return sorted(
            self._concepts.get(i, ()),
            key=lambda c: not any(t.symbol and t.matches(chunk) for t in c.code),
        )

    def implementing(self, question: str, by_similarity: list[int]) -> dict[int, Concept]:
        """The chunks implementing the concepts a question names, best first,
        each with its concept. by_similarity ranks all chunks for the question:
        where a location covers several chunks, the most similar is used."""
        position = {i: n for n, i in enumerate(by_similarity)}
        found: dict[int, Concept] = {}
        for concept in self.ontology.focus(question):
            for target in self.ontology.implementations(concept.id):
                chunks = self.chunks_of(target)
                # In a whole file, prefer functions to the code between them.
                named = [i for i in chunks if self._chunks[i].symbol_name]
                if chunks:
                    best = min(named or chunks, key=lambda i: position.get(i, len(position)))
                    found.setdefault(best, concept)
        return found

    def missing(self) -> list[tuple[str, Target]]:
        """Code locations that match nothing in the index, usually because
        RDKit renamed them."""
        return [
            (c.id, target)
            for c in self.ontology.concepts.values()
            for target in c.code
            if not self.chunks_of(target)
        ]

    def missing_api(self) -> list[tuple[str, str]]:
        """API names that RDKit's Python code, bindings and headers don't contain."""
        offered: set[str] = set()
        for chunk in self._chunks:
            if chunk.project is None and (
                chunk.file_path.startswith("rdkit/")
                or is_wrapper(chunk.file_path)
                or is_header(chunk)
            ):
                offered.update(_NAME_RE.findall(chunk.content))
        return [
            (c.id, name)
            for c in self.ontology.concepts.values()
            for name in c.api
            if name not in offered
            # Lipinski.py builds NumAromaticRings from CalcNumAromaticRings.
            and f"Calc{name}" not in offered
            and not (name.endswith("*") and any(o.startswith(name[:-1]) for o in offered))
        ]


# --- loading ----------------------------------------------------------------


def shipped_ontology_path() -> Path:
    return Path(str(files("rdkit_rag") / "data" / "ontology.toml"))


def _concept(raw: Any, n: int) -> Concept:
    if not isinstance(raw, dict):
        raise OntologyError(f"Concept #{n} must be a table ([[concept]])")
    where = f"Concept {raw.get('id', f'#{n}')!r}"
    known = {f.name for f in fields(Concept)}
    if unknown := set(raw) - known:
        raise OntologyError(f"{where}: unknown keys {sorted(unknown)}")
    values: dict[str, Any] = {}
    for key in known:
        if key in ("id", "kind", "label", "definition"):
            if not isinstance(raw.get(key), str):
                raise OntologyError(f"{where}: {key!r} must be a string")
            values[key] = raw[key]
            continue
        items = raw.get(key, [])
        if not isinstance(items, list) or not all(isinstance(i, str) for i in items):
            raise OntologyError(f"{where}: {key!r} must be a list of strings")
        values[key] = tuple(items)
    values["code"] = tuple(parse_location(item) for item in values["code"])
    return Concept(**values)


def parse_location(text: str) -> Target:
    """ "path/file.cpp#symbol", or "path/file.cpp" for the whole file."""
    path, _, symbol = text.partition("#")
    return Target(path, symbol or None)


def format_location(target: Target) -> str:
    return f"{target.file}#{target.symbol}" if target.symbol else target.file


def load_ontology(path: Path | None = None) -> Ontology:
    """The ontology in a TOML file (default: the one shipped for RDKit)."""
    path = path or shipped_ontology_path()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise OntologyError(f"Cannot read ontology {path}: {e}") from e
    raw = data.get("concept", [])
    if not isinstance(raw, list):
        raise OntologyError(f"In {path}, concepts must be [[concept]] tables")
    return Ontology(
        [_concept(c, n) for n, c in enumerate(raw, start=1)], str(data.get("version", ""))
    )
