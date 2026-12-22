"""Orchestrates the indexing pipeline: scan -> chunk -> embed -> save.

Indexing is incremental. Scanning and chunking the whole repository takes
seconds; embedding takes minutes. So every run re-chunks everything, then
reuses the stored embedding of any chunk whose embedded text is unchanged
and embeds only new or changed chunks. The result is the same as a full
rebuild, but updating after a typical merge embeds only a few dozen chunks.

Projects that use RDKit can be indexed next to it. Their files are stored as
"<project>/<path>", and their code with the RDKit names it uses (usage.py).
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .chunker import chunk_file
from .config import Config
from .descriptions import available_descriptions, with_descriptions
from .embeddings import EmbeddingService, build_contextual_text
from .keyword import KeywordIndex
from .models import Chunk
from .scanner import scan_repository
from .store import (
    ProjectInfo,
    load_chunks,
    load_embeddings,
    load_metadata,
    make_metadata,
    save_chunks,
    save_embeddings,
    save_metadata,
)
from .usage import with_uses

# The name of the main repository where projects are named (search --project).
MAIN = "rdkit"
# All projects without the main repository.
ANY = "any"
# A project's name starts its file paths, so it has to be a plain directory
# name that citations can contain.
_PROJECT_RE = re.compile(r"\w[\w.+-]*", re.ASCII)


class RepositoryNotFoundError(Exception):
    pass


class ProjectError(Exception):
    """A project cannot be indexed under the given name."""


@dataclass
class IndexResult:
    repository_name: str
    files_scanned: int
    files_indexed: int
    chunks_created: int
    chunks_embedded: int
    chunks_reused: int
    # Implementation chunks embedded with a plain-English description.
    chunks_described: int
    # True when no previous embeddings could be reused (first run, --force,
    # a different embedding model, or an unreadable old index).
    full_rebuild: bool
    embedding_model: str
    repository_commit: str | None
    data_dir: Path
    projects: dict[str, ProjectInfo] = field(default_factory=dict)


def embedding_key(text: str) -> str:
    """Cache key for an embedded text. The text already contains the file
    path, symbol, line range, description and content (see
    build_contextual_text), so equal keys mean the embedding would be
    identical: a chunk whose description was added, changed or removed is
    embedded again."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git_commit(repo_path: Path) -> str | None:
    """The checked-out commit, or None if repo_path isn't a git checkout."""
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _reusable_embeddings(config: Config) -> dict[str, np.ndarray]:
    """Embeddings from the existing index, keyed by embedding_key. Empty if
    there is no usable index or it was built with a different model."""
    metadata = load_metadata(config.metadata_path)
    if metadata is None or metadata.embedding_model != config.embedding_model:
        return {}
    try:
        chunks = load_chunks(config.chunks_path)
        embeddings = load_embeddings(config.embeddings_path)
    except (OSError, ValueError):
        return {}
    if not chunks or embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
        return {}
    return {
        embedding_key(build_contextual_text(chunk)): embeddings[row]
        for row, chunk in enumerate(chunks)
    }


def parse_project(text: str) -> tuple[str, Path]:
    """ "path" (named after its directory) or "name=path"."""
    name, equals, path = text.partition("=")
    if not equals:
        name, path = "", text
    resolved = Path(path).expanduser().resolve()
    return name or resolved.name, resolved


def _check_projects(repo_path: Path, projects: Mapping[str, Path]) -> None:
    for name, path in projects.items():
        if not _PROJECT_RE.fullmatch(name):
            raise ProjectError(
                f"{name!r} cannot be a project name (letters, digits and . _ + - only); "
                f"choose one with NAME={path}"
            )
        # Its files would get the same paths as RDKit's.
        if name.lower() in (MAIN, ANY) or (repo_path / name).exists():
            raise ProjectError(
                f"The name {name!r} is already taken; choose another with NAME={path}"
            )
        if not path.is_dir():
            raise RepositoryNotFoundError(f"Project {name!r}: not a directory: {path}")
        if path == repo_path:
            raise ProjectError(f"Project {name!r} is the main repository itself: {path}")


def _project_chunks(name: str, root: Path, config: Config) -> list[Chunk]:
    chunks: list[Chunk] = []
    for relative_path in scan_repository(root, config.max_file_size_bytes):
        found = chunk_file(root, relative_path, max_chunk_lines=config.max_chunk_lines)
        if not found:
            continue
        source = (root / relative_path).read_text(encoding="utf-8", errors="ignore")
        path = f"{name}/{relative_path}"
        for c in with_uses(found, source):
            new_id = Chunk.make_id(path, c.symbol_name, c.start_line, c.end_line)
            chunks.append(c.model_copy(update={"id": new_id, "file_path": path, "project": name}))
    return chunks


def run_index(
    repo_path: Path,
    config: Config,
    force: bool = False,
    embedding_service: EmbeddingService | None = None,
    projects: Mapping[str, Path] | None = None,
) -> IndexResult:
    """Build the index, or update an existing one. force=True ignores any
    existing embeddings and re-embeds everything. projects are the projects to
    index next to the repository, by name."""
    repo_path = repo_path.resolve()
    if not repo_path.is_dir():
        raise RepositoryNotFoundError(f"Not a directory: {repo_path}")
    projects = {name: path.resolve() for name, path in (projects or {}).items()}
    _check_projects(repo_path, projects)

    relative_paths = scan_repository(repo_path, config.max_file_size_bytes)

    all_chunks: list[Chunk] = []
    files_indexed = 0
    for relative_path in relative_paths:
        file_chunks = chunk_file(repo_path, relative_path, max_chunk_lines=config.max_chunk_lines)
        if file_chunks:
            files_indexed += 1
            all_chunks.extend(file_chunks)
    project_info = {}
    for name, path in projects.items():
        found = _project_chunks(name, path, config)
        project_info[name] = ProjectInfo(
            path=str(path), commit=git_commit(path), num_chunks=len(found)
        )
        all_chunks.extend(found)
    all_chunks = with_descriptions(all_chunks, available_descriptions(config))
    chunks_described = sum(chunk.description is not None for chunk in all_chunks)

    cache = {} if force else _reusable_embeddings(config)

    texts = [build_contextual_text(chunk) for chunk in all_chunks]
    rows: list[np.ndarray | None] = [cache.get(embedding_key(t)) for t in texts]
    missing = [i for i, row in enumerate(rows) if row is None]

    if missing:
        # The model is only loaded when something actually needs embedding,
        # so an update with no changes doesn't pay the model start-up cost.
        service = embedding_service or EmbeddingService(config.embedding_model)
        new_vectors = service.embed_texts([texts[i] for i in missing])
        for i, vector in zip(missing, new_vectors, strict=True):
            rows[i] = vector

    if all_chunks:
        embeddings = np.vstack(rows).astype(np.float32, copy=False)
    else:
        embeddings = np.zeros((0, 0), dtype=np.float32)

    chunks_reused = len(all_chunks) - len(missing)
    commit = git_commit(repo_path)

    # Metadata is written last: if anything before it fails, the previous
    # metadata stays in place, and a mismatch between chunks and embeddings
    # just means the next run rebuilds instead of reusing.
    config.data_dir.mkdir(parents=True, exist_ok=True)
    save_chunks(all_chunks, config.chunks_path)
    save_embeddings(embeddings, config.embeddings_path)
    KeywordIndex.build(all_chunks).save(config.keyword_weights_path, config.keyword_vocab_path)
    metadata = make_metadata(
        repo_path,
        len(all_chunks),
        config.embedding_model,
        repository_commit=commit,
        chunks_reused=chunks_reused,
        chunks_described=chunks_described,
        projects=project_info,
    )
    save_metadata(metadata, config.metadata_path)

    return IndexResult(
        repository_name=repo_path.name,
        files_scanned=len(relative_paths),
        files_indexed=files_indexed,
        chunks_created=len(all_chunks),
        chunks_embedded=len(missing),
        chunks_reused=chunks_reused,
        chunks_described=chunks_described,
        full_rebuild=not cache,
        embedding_model=config.embedding_model,
        repository_commit=commit,
        data_dir=config.data_dir,
        projects=project_info,
    )
