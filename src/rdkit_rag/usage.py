"""How projects built on RDKit use it.

An index can hold other repositories next to RDKit (`rdkit-rag index RDKIT
--with PROJECT`). For their code, the RDKit functions each chunk uses are read
from the source when it is indexed (`python_uses`, `cpp_uses`) and stored with
the chunk. UsageIndex then connects those names to RDKit's own code and, through
it, to the concepts of the ontology: "which functions of my projects
canonicalize a molecule?".

Python names are resolved through the file's imports, so `Chem.MolToSmiles`
counts only where `Chem` is RDKit's. What isn't found: methods of RDKit objects
(`mol.GetNumAtoms()`, which would need type inference), `import *`, and RDKit
modules re-exported by a project's own modules. C++ calls are matched by name,
in files that include RDKit headers.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Iterable

from .linking import CALL_RE, FOREIGN_QUALIFIERS, DefinitionIndex, looks_like_code_name, short_name
from .models import Chunk
from .ontology import Concept, ConceptIndex

_RDKIT_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s*[<"](?:rdkit/)?(?:GraphMol|RDGeneral|DataStructs|Geometry|ForceField'
    r"|DistGeom|SimDivPickers|RDBoost)/",
    re.MULTILINE,
)


def _dotted(node: ast.expr, aliases: dict[str, str]) -> str | None:
    """rdkit.Chem.MolToSmiles for the expression Chem.MolToSmiles, if Chem was
    imported from RDKit."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id not in aliases:
        return None
    return ".".join([aliases[node.id], *reversed(parts)])


def _is_rdkit(module: str) -> bool:
    return module == "rdkit" or module.startswith("rdkit.")


def _ends_with(used: str, name: str) -> bool:
    """rdkit.Chem.MolToSmiles ends with MolToSmiles and Chem.MolToSmiles."""
    wanted = re.split(r"::|\.", name)
    return re.split(r"::|\.", used)[-len(wanted) :] == wanted


def python_uses(source: str) -> list[tuple[int, str]]:
    """(line, full name) of every use of an RDKit name in a Python file."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return []
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                if _is_rdkit(name.name):
                    # `import rdkit.Chem` binds rdkit, not rdkit.Chem.
                    aliases[name.asname or "rdkit"] = name.name if name.asname else "rdkit"
        elif isinstance(node, ast.ImportFrom) and not node.level and _is_rdkit(node.module or ""):
            for name in node.names:
                aliases[name.asname or name.name] = f"{node.module}.{name.name}"
    if not aliases:
        return []

    found = []
    inner: set[int] = set()  # the Chem.Draw inside Chem.Draw.MolToImage
    for node in ast.walk(tree):  # outer expressions come before inner ones
        if not isinstance(node, ast.Attribute | ast.Name) or id(node) in inner:
            continue
        name = _dotted(node, aliases)
        if name is None:
            continue
        part = node
        while isinstance(part, ast.Attribute):
            part = part.value
            inner.add(id(part))
        # rdkit.Chem on its own is a module, not something it offers.
        if name.count(".") >= 2:
            found.append((node.lineno, name))
    return found


def cpp_uses(source: str) -> list[tuple[int, str]]:
    """(line, name) of the function calls in a C++ file that includes RDKit
    headers. Which of them are RDKit's is decided by UsageIndex."""
    if not _RDKIT_INCLUDE_RE.search(source):
        return []
    found = []
    for n, line in enumerate(source.split("\n"), start=1):
        for qualifier, name in CALL_RE.findall(line.split("//")[0]):
            if qualifier.startswith(FOREIGN_QUALIFIERS):
                continue
            if qualifier or looks_like_code_name(name):
                found.append((n, qualifier + name))
    return found


def with_uses(chunks: list[Chunk], source: str) -> list[Chunk]:
    """The chunks of one file, each with the RDKit names it uses."""
    language = chunks[0].language if chunks else None
    if language == "Python":
        uses = python_uses(source)
    elif language == "C++":
        uses = cpp_uses(source)
    else:
        return chunks
    if not uses:
        return chunks
    return [
        c.model_copy(
            update={"uses": sorted({u for n, u in uses if c.start_line <= n <= c.end_line})}
        )
        for c in chunks
    ]


class UsageIndex:
    """Connects the RDKit names that project code uses to RDKit's own code and
    the concepts it implements."""

    def __init__(
        self, chunks: list[Chunk], definitions: DefinitionIndex, concepts: ConceptIndex | None
    ):
        self._chunks = chunks
        self._definitions = definitions
        self._concepts = concepts
        self._modules: dict[tuple[str, str], int] = {}
        own: dict[str, set[str]] = defaultdict(set)
        for i, c in enumerate(chunks):
            if c.symbol_name is None:
                continue
            if c.project is None and c.language == "Python":
                self._modules.setdefault((c.file_path, c.symbol_name), i)
            elif c.project is not None and c.language == "C++":
                own[c.project].add(short_name(c.symbol_name))

        # Chunk -> {name used: the RDKit chunk defining it, if known}.
        self.uses: dict[int, dict[str, int | None]] = {}
        resolved: dict[str, int | None] = {}
        for i, c in enumerate(chunks):
            if c.project is None or not c.uses:
                continue
            used: dict[str, int | None] = {}
            for name in c.uses:
                if name not in resolved:
                    resolved[name] = self.resolve(name)
                target = resolved[name]
                if "." not in name and (target is None or short_name(name) in own[c.project]):
                    continue  # a C++ call that isn't RDKit's
                used[name] = target
            if used:
                self.uses[i] = used

    def resolve(self, name: str) -> int | None:
        """The RDKit chunk that defines a used name."""
        if "." not in name:
            return self._definitions.cpp_definition(name)
        parts = name.split(".")
        # rdkit/Chem/Scaffolds/MurckoScaffold.py defines
        # rdkit.Chem.Scaffolds.MurckoScaffold.GetScaffoldForMol.
        for split in range(len(parts) - 1, 1, -1):
            path, symbol = "/".join(parts[:split]), ".".join(parts[split:])
            for file in (f"{path}.py", f"{path}/__init__.py"):
                if (file, symbol) in self._modules:
                    return self._modules[file, symbol]
        # Otherwise it is C++ code bound to Python, or re-exported (AllChem).
        # Chem.SanitizeFlags.SANITIZE_ALL is part of SanitizeFlags.
        for part in reversed(parts[2:]):
            found = self._definitions.definition(part)
            if found is not None and self._offers(found, part):
                return found
        return None

    def _offers(self, i: int, name: str) -> bool:
        """Whether a definition found by name can be what RDKit's Python API
        calls that name, rather than something unrelated: a constant ERROR
        isn't a parser's error() in Contrib/."""
        chunk = self._chunks[i]
        if chunk.project is not None or not looks_like_code_name(name):
            return False
        return chunk.language == "C++" or chunk.file_path.startswith("rdkit/")

    def names(self, i: int) -> list[str]:
        """The RDKit names a chunk uses."""
        return sorted(self.uses.get(i, ()))

    def concepts(self, i: int) -> list[Concept]:
        """The concepts whose code a chunk uses."""
        found: dict[str, Concept] = {}
        for name, target in self.uses.get(i, {}).items():
            for concept in self.concepts_of(name, target):
                found.setdefault(concept.id, concept)
        return list(found.values())

    def concepts_of(self, name: str, target: int | None) -> list[Concept]:
        if self._concepts is None:
            return []
        # The most specific part of the name that the ontology knows.
        parts = name.split(".")[2:] if "." in name else [short_name(name)]
        found: list[Concept] = []
        for part in reversed(parts):
            if found := self._concepts.ontology.api_concepts(part):
                break
        if target is not None:
            found = found + [c for c in self._concepts.concepts(target) if c not in found]
        return found

    def users_of_concepts(self, wanted: Iterable[str]) -> list[int]:
        """The chunks that use code of any of these concepts (by id)."""
        ids = set(wanted)
        return [i for i in self.uses if any(c.id in ids for c in self.concepts(i))]

    def users_of_name(self, name: str) -> list[int]:
        """The chunks that use an RDKit function, given by its last name
        (MolToSmiles) or any longer ending (Chem.MolToSmiles)."""
        return [i for i, used in self.uses.items() if any(_ends_with(u, name) for u in used)]

    def names_for(self, i: int, name: str, concept_ids: set[str]) -> list[str]:
        """Of the RDKit names a chunk uses, those that belong to the concepts,
        or without concepts, those that end with name."""
        used = self.uses[i].items()
        if concept_ids:
            return sorted(
                u for u, t in used if any(c.id in concept_ids for c in self.concepts_of(u, t))
            )
        return sorted(u for u, _ in used if _ends_with(u, name))
