"""Projects that use RDKit: what they use, and finding it."""

from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from rdkit_rag.cli import app
from rdkit_rag.config import Config
from rdkit_rag.indexer import ProjectError, RepositoryNotFoundError, parse_project, run_index
from rdkit_rag.linking import DefinitionIndex
from rdkit_rag.ontology import ConceptIndex, load_ontology
from rdkit_rag.rdf import code_to_turtle, ontology_to_turtle
from rdkit_rag.retriever import Retriever
from rdkit_rag.store import load_chunks, load_metadata
from rdkit_rag.usage import UsageIndex, cpp_uses, python_uses


@pytest.mark.parametrize(
    "source, expected",
    [
        ("from rdkit import Chem\nChem.MolToSmiles(m)", ["rdkit.Chem.MolToSmiles"]),
        ("from rdkit import Chem as C\nC.MolToSmiles(m)", ["rdkit.Chem.MolToSmiles"]),
        ("from rdkit.Chem import MolToSmiles as s\ns(m)", ["rdkit.Chem.MolToSmiles"]),
        ("import rdkit.Chem\nrdkit.Chem.MolToSmiles(m)", ["rdkit.Chem.MolToSmiles"]),
        (
            "import rdkit.Chem.AllChem as A\nA.EmbedMolecule(m)",
            ["rdkit.Chem.AllChem.EmbedMolecule"],
        ),
        # An import inside a function, and a name passed on without a call.
        (
            "def f():\n    from rdkit import Chem\n    return map(Chem.AddHs, ms)",
            ["rdkit.Chem.AddHs"],
        ),
        # Only the whole name counts, not the Chem.Draw inside it.
        ("from rdkit import Chem\nChem.Draw.MolToImage(m)", ["rdkit.Chem.Draw.MolToImage"]),
        ("from rdkit import Chem\nChem.MolFromSmiles(s).GetAtoms()", ["rdkit.Chem.MolFromSmiles"]),
        # Another library's Chem, a relative import, a module by itself.
        ("from openeye import Chem\nChem.MolToSmiles(m)", []),
        ("from .rdkit import Chem\nChem.MolToSmiles(m)", []),
        ("from rdkitten import Chem\nChem.MolToSmiles(m)", []),
        ("from rdkit import Chem\nf(Chem)", []),
        ("# Chem.MolToSmiles\nx = 'from rdkit import Chem'", []),
        ("def broken(:", []),
    ],
)
def test_python_uses(source, expected):
    assert [name for _, name in python_uses(source)] == expected


def test_cpp_uses_needs_an_rdkit_header():
    body = "auto *m = RDKit::SmilesToMol(s);  // MolOps::addHs(m)\nstd::move(x); mol.getNumAtoms();"
    assert cpp_uses(body) == []
    assert cpp_uses("#include <GraphMol/ROMol.h>\n" + body) == [(2, "RDKit::SmilesToMol")]


RDKIT = {
    "Code/GraphMol/SmilesParse/SmilesWrite.cpp": (
        "std::string MolToSmiles(const ROMol &mol) {\n  return write(mol);\n}\n"
    ),
    "Code/GraphMol/MolOps.cpp": "void sanitizeMol(RWMol &mol) {\n  cleanUp(mol);\n}\n",
    "rdkit/Chem/Scaffolds/MurckoScaffold.py": (
        "def GetScaffoldForMol(mol):\n    return strip_side_chains(mol)\n"
    ),
}
PROJECT = {
    "tools/clean.py": (
        "from rdkit import Chem\n"
        "from rdkit.Chem.Scaffolds import MurckoScaffold\n\n\n"
        "def tidy(mol):\n    Chem.SanitizeMol(mol)\n    return Chem.MolToSmiles(mol)\n\n\n"
        "def frame(mol):\n    return MurckoScaffold.GetScaffoldForMol(mol)\n\n\n"
        "def confs(mol, params=Chem.rdDistGeom.ETKDGv3()):\n    return mol\n\n\n"
        "def unrelated():\n    return 'canonical SMILES'\n"
    ),
    "src/fast.cpp": (
        "#include <GraphMol/MolOps.h>\n\n"
        "std::string helper(const ROMol &m) {\n  return m.name();\n}\n\n"
        "void run(RWMol &m) {\n  MolOps::sanitizeMol(m);\n  ownHelper(m);\n}\n"
    ),
}


class FakeEmbeddings:
    model_name = "fake"

    def embed_texts(self, texts):
        return np.ones((len(texts), 4), dtype=np.float32)

    def embed_query(self, text):
        return np.ones(4, dtype=np.float32)


def _write(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


@pytest.fixture
def indexed(tmp_path: Path):
    rdkit = _write(tmp_path / "rdkit-src", RDKIT)
    mine = _write(tmp_path / "mine", PROJECT)
    config = Config(data_dir=tmp_path / "data", embedding_model="fake")
    run_index(rdkit, config, embedding_service=FakeEmbeddings(), projects={"mine": mine})
    return config, rdkit, mine


def _usage(config):
    chunks = load_chunks(config.chunks_path)
    definitions = DefinitionIndex(chunks)
    concepts = ConceptIndex(load_ontology(), chunks)
    return chunks, UsageIndex(chunks, definitions, concepts)


def _symbols(chunks, found):
    return {chunks[i].symbol_name for i in found}


def test_project_code_is_connected_to_rdkit_code_and_concepts(indexed):
    chunks, usage = _usage(indexed[0])
    at = {c.symbol_name: i for i, c in enumerate(chunks) if c.project}
    assert usage.names(at["tidy"]) == ["rdkit.Chem.MolToSmiles", "rdkit.Chem.SanitizeMol"]
    targets = {chunks[t].symbol_name for t in usage.uses[at["tidy"]].values()}
    assert targets == {"MolToSmiles", "sanitizeMol"}
    scaffold = usage.uses[at["frame"]]["rdkit.Chem.Scaffolds.MurckoScaffold.GetScaffoldForMol"]
    assert chunks[scaffold].file_path == "rdkit/Chem/Scaffolds/MurckoScaffold.py"
    # C++: RDKit's function, not the project's own.
    assert usage.names(at["run"]) == ["MolOps::sanitizeMol"]
    assert at["unrelated"] not in usage.uses


def test_uses_and_users_agree(indexed):
    """From code to concepts and back again, for everything used."""
    chunks, usage = _usage(indexed[0])
    for i in usage.uses:
        for concept in usage.concepts(i):
            assert i in usage.users_of_concepts([concept.id])
        for name in usage.names(i):
            assert i in usage.users_of_name(name)
    assert _symbols(chunks, usage.users_of_name("SanitizeMol")) == {"tidy"}
    assert _symbols(chunks, usage.users_of_name("Mol")) == set()
    # ETKDGv3 has no definition here: the ontology names it directly.
    assert _symbols(chunks, usage.users_of_concepts(["conformer-generation"])) == {"confs"}


def test_rdkit_paths_stay_and_project_paths_start_with_its_name(indexed):
    config, rdkit, mine = indexed
    chunks = load_chunks(config.chunks_path)
    for c in chunks:
        root, path = (rdkit, c.file_path) if c.project is None else (mine.parent, c.file_path)
        lines = (root / path).read_text().split("\n")
        assert "\n".join(lines[c.start_line - 1 : c.end_line]).strip() == c.content.strip()
    assert len({c.id for c in chunks}) == len(chunks)
    info = load_metadata(config.metadata_path).projects["mine"]
    assert Path(info.path) == mine.resolve()
    assert info.num_chunks == sum(c.project == "mine" for c in chunks)


def test_adding_a_project_leaves_rdkit_chunks_unchanged(indexed, tmp_path):
    config, rdkit, _ = indexed
    alone = Config(data_dir=tmp_path / "alone", embedding_model="fake")
    run_index(rdkit, alone, embedding_service=FakeEmbeddings())
    with_project = load_chunks(config.chunks_path)
    assert [c for c in with_project if c.project is None] == load_chunks(alone.chunks_path)


@pytest.mark.parametrize("mode", ["hybrid", "vector", "keyword"])
def test_search_can_be_limited_to_a_project(indexed, mode):
    retriever = Retriever(indexed[0], embedding_service=FakeEmbeddings())

    def projects(name):
        found = retriever.search("sanitize mol to smiles", 20, mode, project=name)
        return {r.chunk.project for r in found}

    assert projects("mine") == {"mine"}
    assert projects("any") == {"mine"}
    assert projects("rdkit") == {None}
    assert projects(None) == {"mine", None}
    with pytest.raises(ValueError, match="it has rdkit, mine"):
        projects("other")


def test_results_say_what_they_use(indexed):
    retriever = Retriever(indexed[0], embedding_service=FakeEmbeddings())
    results = retriever.search("scaffold frame", 20, project="mine")
    frame = next(r for r in results if r.chunk.symbol_name == "frame")
    assert frame.uses == ["rdkit.Chem.Scaffolds.MurckoScaffold.GetScaffoldForMol"]
    assert "Scaffold extraction" in frame.uses_concepts


@pytest.mark.parametrize("name", ["rdkit", "RDKit", "any", "Code", "a/b", "", "my project", "../x"])
def test_unusable_project_names_are_refused(indexed, name):
    config, rdkit, mine = indexed
    with pytest.raises(ProjectError):
        run_index(rdkit, config, embedding_service=FakeEmbeddings(), projects={name: mine})


def test_parse_project(tmp_path):
    assert parse_project(str(tmp_path / "mine")) == ("mine", (tmp_path / "mine").resolve())
    assert parse_project(f"x={tmp_path}") == ("x", tmp_path.resolve())


def test_cli_remembers_lists_and_drops_projects(indexed, monkeypatch):
    config, rdkit, mine = indexed
    monkeypatch.setenv("RDKIT_RAG_DATA_DIR", str(config.data_dir))
    monkeypatch.setenv("EMBEDDING_MODEL", "fake")
    monkeypatch.setattr("rdkit_rag.indexer.EmbeddingService", lambda name: FakeEmbeddings())

    def run(*args, code=0):
        result = CliRunner().invoke(app, list(args))
        assert result.exit_code == code, result.output
        return result.output

    assert "4 use RDKit" in run("projects")
    output = run("uses", "SanitizeMol")
    assert "mine/tools/clean.py" in output and "tidy" in output and "1 place\n" in output
    assert "frame" in run("uses", "scaffold-extraction")
    assert "No project code" in run("uses", "kekulization", code=1)

    run("index", str(rdkit))  # remembered
    assert set(load_metadata(config.metadata_path).projects) == {"mine"}
    assert "No project 'x'" in run("index", str(rdkit), "--without", "x", code=1)
    run("index", str(rdkit), "--without", "mine")
    assert load_metadata(config.metadata_path).projects == {}
    assert all(c.project is None for c in load_chunks(config.chunks_path))
    assert "No projects" in run("projects")


def test_a_project_that_moved_away_is_reported_and_the_index_kept(indexed, tmp_path):
    config, rdkit, _ = indexed
    before = config.chunks_path.read_bytes()
    with pytest.raises(RepositoryNotFoundError, match="'gone'"):
        run_index(rdkit, config, projects={"gone": tmp_path / "gone"})
    assert config.chunks_path.read_bytes() == before


def test_uses_survive_the_rdf_round_trip(indexed):
    rdflib = pytest.importorskip("rdflib")
    chunks, usage = _usage(indexed[0])
    turtle = [
        *ontology_to_turtle(load_ontology()),
        *code_to_turtle(chunks, DefinitionIndex(chunks), usage),
    ]
    graph = rdflib.Graph().parse(data="".join(turtle), format="turtle")
    rows = graph.query(
        """PREFIX rr: <https://github.com/rezabagher/rdkit-rag/ontology#>
        SELECT ?path ?symbol ?name ?concept WHERE {
          ?code rr:inProject/rdfs:label "mine" ; rr:path ?path ; rr:symbol ?symbol ;
                rr:usesName ?name ; rr:usesConcept ?concept }"""
    )
    read = {(str(p), str(s), str(n), str(c).rsplit("/", 1)[1]) for p, s, n, c in rows}
    assert read == {
        (chunks[i].file_path, chunks[i].symbol_name, name, concept.id)
        for i in usage.uses
        for name in usage.names(i)
        for concept in usage.concepts(i)
    }
