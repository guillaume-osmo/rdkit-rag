"""The RDF export, read back by an independent parser."""

from urllib.parse import unquote

import pytest

from rdkit_rag.evaluation import Target
from rdkit_rag.linking import DefinitionIndex
from rdkit_rag.models import Chunk
from rdkit_rag.ontology import RELATIONS, VOCABULARIES, Concept, Ontology, load_ontology
from rdkit_rag.rdf import BASE, PREDICATES, code_to_turtle, ontology_to_turtle

rdflib = pytest.importorskip("rdflib")
from rdflib import OWL, RDF, RDFS, SKOS, Namespace  # noqa: E402

RR = Namespace(BASE + "#")


def _parse(parts):
    return rdflib.Graph().parse(data="".join(parts), format="turtle")


def _expand(name):
    prefix, local = name.split(":")
    return {"rr": RR, "skos": SKOS}[prefix][local]


def _rebuild(graph):
    """The ontology in a graph, using nothing but the graph."""
    concepts = []
    kinds = {
        RR[k]: k.lower() for k in ("Entity", "Representation", "Process", "Property", "Resource")
    }
    for kind_iri, kind in kinds.items():
        for node in graph.subjects(RDF.type, kind_iri):
            fields = {}
            for field, predicate in PREDICATES.items():
                values = [str(o) for o in graph.objects(node, _expand(predicate))]
                if field.endswith("_match"):
                    values = [
                        f"{prefix}:{v.removeprefix(base)}"
                        for v in values
                        for prefix, base in VOCABULARIES.items()
                        if v.startswith(base)
                    ]
                else:
                    values = [v.removeprefix(f"{BASE}/concept/") for v in values]
                fields[field] = tuple(sorted(values))
            fields["code"] = tuple(
                sorted(
                    (
                        Target(
                            str(graph.value(o, RR.path)),
                            graph.value(o, RR.symbol) and str(graph.value(o, RR.symbol)),
                        )
                        for o in graph.objects(node, RR.implementedBy)
                    ),
                    key=str,
                )
            )
            concepts.append(
                Concept(
                    id=str(node).removeprefix(f"{BASE}/concept/"),
                    kind=kind,
                    label=str(graph.value(node, SKOS.prefLabel)),
                    definition=str(graph.value(node, SKOS.definition)),
                    synonyms=tuple(sorted(map(str, graph.objects(node, SKOS.altLabel)))),
                    api=tuple(sorted(map(str, graph.objects(node, RR.apiName)))),
                    **fields,
                )
            )
    return Ontology(concepts, str(graph.value(RR.scheme, OWL.versionInfo)))


def _unordered(ontology):
    """RDF has no order, so compare with every list sorted."""
    names = ("synonyms", "code", "api", *PREDICATES)
    return Ontology(
        [
            Concept(
                c.id,
                c.kind,
                c.label,
                c.definition,
                **{n: tuple(sorted(getattr(c, n), key=str)) for n in names},
            )
            for c in ontology.concepts.values()
        ],
        ontology.version,
    )


def test_shipped_ontology_survives_the_round_trip():
    original = load_ontology()
    rebuilt = _rebuild(_parse(ontology_to_turtle(original)))
    assert rebuilt == _unordered(original)
    assert rebuilt.problems() == []


def test_awkward_text_survives_the_round_trip():
    awkward = 'a "quoted" \\ back\\slash\nnew\r\tline é 😀 \\n'
    original = Ontology(
        [Concept("x", "entity", awkward, awkward, code=(Target("a b/<c>.cpp", "operator<<"),))], "1"
    )
    assert _rebuild(_parse(ontology_to_turtle(original))) == original


def test_schema_defines_every_term_in_use():
    graph = _parse(ontology_to_turtle(load_ontology()))
    used = {t for s, p, o in graph for t in (p, o) if str(t).startswith(str(RR))} - {RR.scheme}
    defined = {
        s
        for t in (OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty)
        for s in graph.subjects(RDF.type, t)
    }
    assert used <= defined


def test_schema_states_the_same_domains_and_ranges_as_the_checks():
    graph = _parse(ontology_to_turtle(load_ontology()))

    def kinds(node):
        union = graph.value(node, OWL.unionOf)
        members = graph.items(union) if union else [node]
        return {str(m).removeprefix(str(RR)).lower() for m in members}

    for relation in ("requires", "input", "output"):
        starts, ends = RELATIONS[relation]
        prop = _expand(PREDICATES[relation])
        assert kinds(graph.value(prop, RDFS.domain)) == starts
        assert kinds(graph.value(prop, RDFS.range)) == ends


def _chunk(path, language, symbol, start, end, content):
    return Chunk(
        id=path,
        file_path=path,
        language=language,
        symbol_name=symbol,
        start_line=start,
        end_line=end,
        content=content,
    )


def test_code_layer():
    wrapper = 'python::def("SmilesToMol", RDKit::SmilesToMol, "doc");'
    chunks = [
        _chunk("Code/Parse.cpp", "C++", "SmilesToMol", 1, 3, "ROMol *SmilesToMol() {}"),
        _chunk("Code/Wrap/rdmolfiles.cpp", "C++", None, 1, 3, wrapper),
        _chunk("Code/test1.cpp", "C++", "testIt", 1, 3, "SmilesToMol();"),
        _chunk("Docs/Book/Start.md", "Markdown", "Start", 4, 9, "Use `SmilesToMol`."),
    ]
    graph = _parse(code_to_turtle_with_schema(chunks))
    code = next(graph.subjects(RR.symbol, rdflib.Literal("SmilesToMol")))
    assert unquote(str(code)) == f"{BASE}/code/Code/Parse.cpp#SmilesToMol"
    name = graph.value(predicate=RR.bindsTo, object=code)
    assert str(graph.value(name, RDFS.label)) == "SmilesToMol"
    assert [str(graph.value(s, RR.path)) for s in graph.subjects(RR.exercises, code)] == [
        "Code/test1.cpp"
    ]
    documents = list(graph.subjects(RR.documents, code))
    assert [int(graph.value(s, RR.startLine)) for s in documents] == [4]


def code_to_turtle_with_schema(chunks):
    return [*ontology_to_turtle(Ontology([])), *code_to_turtle(chunks, DefinitionIndex(chunks))]
