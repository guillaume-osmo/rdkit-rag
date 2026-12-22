from dataclasses import replace

import pytest

from rdkit_rag.evaluation import Target
from rdkit_rag.models import Chunk
from rdkit_rag.ontology import (
    Concept,
    ConceptIndex,
    Ontology,
    OntologyError,
    format_location,
    load_ontology,
    parse_location,
)


def _c(id, kind="process", **fields):
    values = {"label": id.replace("-", " "), "definition": "Something."} | fields
    return Concept(id, kind, **values)


def _chunk(path, symbol=None, start=1):
    return Chunk(
        id=f"{path}-{symbol}-{start}",
        file_path=path,
        language="C++",
        symbol_name=symbol,
        start_line=start,
        end_line=start + 1,
        content="code",
    )


SMILES = _c("smiles", "representation", synonyms=("smiles string",))
MOLECULE = _c("molecule", "entity")
PARSING = _c(
    "smiles-parsing",
    input=("smiles",),
    output=("molecule",),
    code=(Target("Parse.cpp", "parse"),),
)


# --- the shipped ontology ---


@pytest.fixture(scope="module")
def shipped():
    return load_ontology()


def test_shipped_ontology_is_consistent(shipped):
    assert shipped.problems() == []
    assert len(shipped.concepts) > 200


def test_every_name_leads_back_to_its_concept(shipped):
    for concept in shipped.concepts.values():
        for name in concept.names:
            assert concept.id in {m.concept.id for m in shipped.match(name)}, name


def test_concept_to_code_and_back(shipped):
    # An index holding exactly the code the ontology names.
    targets = dict.fromkeys(t for c in shipped.concepts.values() for t in c.code)
    index = ConceptIndex(shipped, [_chunk(t.file, t.symbol) for t in targets])
    assert index.missing() == []
    for concept in shipped.concepts.values():
        for target in concept.code:
            for i in index.chunks_of(target):
                assert concept in index.concepts(i)


# --- consistency rules ---


@pytest.mark.parametrize(
    "concepts, expected",
    [
        ([_c("a"), _c("a")], "defined more than once"),
        ([_c("Bad_Id")], "ids are"),
        ([_c("a", "thing")], "unknown kind"),
        ([_c("a", definition=" ")], "no definition"),
        ([_c("a", label="the")], "no content words"),
        ([_c("a"), _c("b", synonyms=("A",))], "already belongs"),
        ([_c("a", close_match=("FOO:1",))], "known vocabulary"),
        ([_c("a", broader=("gone",))], "unknown concept"),
        ([_c("a", broader=("b",)), _c("b", "entity")], "cannot point to"),
        ([_c("a", "entity", input=("b",)), _c("b", "entity")], "cannot have"),
        ([_c("a", requires=("b",)), _c("b", requires=("a",))], "leads back"),
        ([_c("a", broader=("b", "c")), _c("b", broader=("c",)), _c("c")], "already implied"),
        ([_c("a", broader=("b",)), _c("b", related=("a",))], "already in its hierarchy"),
        ([_c("a", related=("a",))], "related to itself"),
        ([_c("a", requires=("b", "b")), _c("b")], "twice"),
    ],
)
def test_problems_are_reported(concepts, expected):
    assert any(expected in p for p in Ontology(concepts).problems())


def test_relations_are_inferred():
    ontology = Ontology(
        [
            _c("one", broader=("two",)),
            _c("two", broader=("three",)),
            _c("three", related=("four",)),
            _c("four"),
        ]
    )
    assert ontology.problems() == []
    assert ontology.ancestors("one") == {"two", "three"}
    assert ontology.related("four") == {"three"}


# --- questions ---


def _ids(ontology, question):
    return [m.concept.id for m in ontology.match(question)]


def test_match_ignores_word_order_and_endings():
    ontology = Ontology([_c("ring-perception"), _c("other")])
    assert _ids(ontology, "Perception of rings?") == ["ring-perception"]
    assert _ids(ontology, "Which ring is this?") == []


def test_longer_name_hides_the_shorter_one_inside_it():
    ontology = Ontology([_c("substructure"), _c("maximum-common-substructure")])
    assert _ids(ontology, "find the maximum common substructure") == ["maximum-common-substructure"]


def test_process_is_recognized_by_what_it_takes_and_produces():
    ontology = Ontology([SMILES, MOLECULE, PARSING])
    matches = ontology.match("How does a SMILES string become a molecule?")
    assert matches[0].concept == PARSING and matches[0].inferred
    assert PARSING.id not in _ids(ontology, "What is SMILES?")


def test_concept_without_code_uses_its_narrower_concepts():
    child = replace(PARSING, broader=("parsing",))
    ontology = Ontology([SMILES, MOLECULE, child, _c("parsing")])
    assert ontology.implementations("parsing") == list(PARSING.code)


# --- connection to the index ---


def test_implementing_picks_the_most_similar_chunk_of_a_file():
    # Enough concepts that one word can be specific.
    others = [_c(f"other-{n}") for n in range(30)]
    ontology = Ontology([_c("depiction", code=(Target("draw.cpp"),)), *others])
    chunks = [_chunk("draw.cpp"), _chunk("draw.cpp", "a", 5), _chunk("draw.cpp", "b", 9)]
    index = ConceptIndex(ontology, chunks)
    found = index.implementing("depiction", [0, 2, 1])
    assert [(i, c.id) for i, c in found.items()] == [(2, "depiction")]
    assert index.implementing("something else", [0, 2, 1]) == {}


def test_missing_code_is_reported():
    index = ConceptIndex(Ontology([SMILES, MOLECULE, PARSING]), [_chunk("Parse.cpp", "renamed")])
    assert index.missing() == [("smiles-parsing", Target("Parse.cpp", "parse"))]


# --- loading ---


def test_location_round_trip():
    for text in ("a/b.cpp", "a/b.cpp#N::f"):
        assert format_location(parse_location(text)) == text


@pytest.mark.parametrize(
    "text",
    [
        "not toml",
        'concept = "x"',
        "concept = [1]",
        '[[concept]]\nid = "a"',
        '[[concept]]\nid = "a"\nkind = "k"\nlabel = "l"\ndefinition = "d"\ntypo = []',
        '[[concept]]\nid = "a"\nkind = "k"\nlabel = "l"\ndefinition = "d"\nbroader = "b"',
    ],
)
def test_unreadable_files_raise(tmp_path, text):
    path = tmp_path / "o.toml"
    path.write_text(text)
    with pytest.raises(OntologyError):
        load_ontology(path)
