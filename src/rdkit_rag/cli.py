"""CLI entrypoints for rdkit-rag: index, describe, search, ask, serve, eval."""

from __future__ import annotations

import json
import time
from collections import Counter
from enum import Enum
from pathlib import Path

import typer

from .answering import answer_question, describe_pair
from .citations import describe_citations
from .config import Config, get_config
from .descriptions import available_descriptions, chunks_to_describe, generate_descriptions
from .evaluation import (
    QuestionSetError,
    default_questions_path,
    evaluate,
    load_questions,
    missing_targets,
    report_to_dict,
    same_commit,
)
from .indexer import (
    ProjectError,
    RepositoryNotFoundError,
    parse_project,
    run_index,
)
from .linking import DefinitionIndex
from .ollama_client import (
    OllamaClient,
    OllamaModelNotFoundError,
    OllamaRequestError,
    OllamaUnavailableError,
)
from .ontology import ConceptIndex, OntologyError, format_location, load_ontology
from .rdf import code_to_turtle, ontology_to_turtle
from .retriever import CorruptIndexError, EmptyIndexError, Retriever, SearchResult
from .server import DEFAULT_PORT, SearchService, ServerUnavailableError, connect, make_server
from .server import server_url as make_server_url
from .store import atomic_write, load_chunks, load_metadata
from .usage import UsageIndex


class SearchMode(str, Enum):
    hybrid = "hybrid"
    vector = "vector"
    keyword = "keyword"


MODE_HELP = (
    "hybrid: combine meaning-based (vector) and keyword (BM25) ranking; "
    "vector: meaning only; keyword: exact words and identifiers only "
    "(fast, no embedding model needed)."
)


def _describe_score(result) -> str:
    ranks = []
    if result.vector_rank is not None:
        ranks.append(f"vector #{result.vector_rank}")
    if result.keyword_rank is not None:
        ranks.append(f"keyword #{result.keyword_rank}")
    if result.linked_from is not None:
        ranks.append(f"defines {result.linked_from}")
    if result.concept is not None:
        ranks.append(f"implements {result.concept}")
    suffix = f"  ({', '.join(ranks)})" if ranks else ""
    return f"Score: {result.score:.4g}{suffix}"


PROJECT_HELP = (
    "Search only this project (see `rdkit-rag projects`), 'any' for all projects without "
    "RDKit, or 'rdkit' for RDKit itself. Default: everything indexed."
)


class _Searcher:
    """Searches through a running `rdkit-rag serve` if there is one for this
    index, otherwise in this process."""

    def __init__(self, config: Config):
        self.config = config

    def search(
        self, query: str, top_k: int = 8, mode: str = "hybrid", project: str | None = None
    ) -> list[SearchResult]:
        client = connect(self.config)
        if client is not None:
            try:
                return client.search(query, top_k=top_k, mode=mode, project=project)
            except ServerUnavailableError:
                pass  # the server went away: search here instead
        return Retriever(self.config).search(query, top_k=top_k, mode=mode, project=project)


app = typer.Typer(
    name="rdkit-rag",
    help="Local RAG for exploring the RDKit codebase.",
    add_completion=False,
)


@app.command()
def index(
    repo_path: Path = typer.Argument(..., help="Path to a local RDKit repository."),
    force: bool = typer.Option(
        False, "--force", help="Re-embed everything (ignore existing embeddings)."
    ),
    with_projects: list[str] = typer.Option(
        [],
        "--with",
        metavar="[NAME=]PATH",
        help="Also index a project that uses RDKit (repeatable). Remembered: later runs "
        "update it too.",
    ),
    without: list[str] = typer.Option(
        [], "--without", metavar="NAME", help="Stop indexing a project (repeatable)."
    ),
) -> None:
    """Build the index, or update it after the repository changes.

    Re-running on an existing index only embeds new or changed code, so run
    it again after every git pull.
    """
    config = get_config()
    metadata = load_metadata(config.metadata_path)
    projects = {n: Path(p.path) for n, p in metadata.projects.items()} if metadata else {}
    for name in without:
        if projects.pop(name, None) is None:
            typer.secho(f"No project {name!r} in the index.", fg=typer.colors.RED)
            raise typer.Exit(code=1)
    added: set[str] = set()
    for text in with_projects:
        name, path = parse_project(text)
        if name in added:
            typer.secho(
                f"Two projects are named {name!r}; name one with --with NAME=PATH.",
                fg=typer.colors.RED,
            )
            raise typer.Exit(code=1)
        added.add(name)
        projects[name] = path
    try:
        result = run_index(repo_path, config, force=force, projects=projects)
    except (RepositoryNotFoundError, ProjectError) as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(code=1)

    typer.echo()
    typer.echo(f"Repository: {result.repository_name}")
    if result.repository_commit:
        typer.echo(f"Commit: {result.repository_commit[:12]}")
    typer.echo(f"Files scanned: {result.files_scanned}")
    typer.echo(f"Files indexed: {result.files_indexed}")
    typer.echo(f"Chunks: {result.chunks_created:,}")
    for name, info in result.projects.items():
        typer.echo(f"  of project {name}: {info.num_chunks:,}")
    if config.use_descriptions:
        typer.echo(f"With descriptions: {result.chunks_described:,}")
    if result.full_rebuild:
        typer.echo(f"Full rebuild: {result.chunks_embedded:,} chunks embedded")
    else:
        typer.echo(
            f"Updated: {result.chunks_embedded:,} new/changed chunks embedded, "
            f"{result.chunks_reused:,} reused"
        )
    typer.echo(f"Embedding model: {result.embedding_model}")
    typer.echo(f"Index location: {result.data_dir}/")


def _available_ollama(config: Config, model: str) -> OllamaClient:
    """A client for the model, or exit with advice if Ollama is down or the
    model isn't installed."""
    ollama_client = OllamaClient(model=model, host=config.ollama_host)
    try:
        ollama_client.check_available()
    except OllamaUnavailableError as e:
        typer.secho("Ollama is not available.", fg=typer.colors.RED)
        typer.echo()
        typer.echo(str(e))
        typer.echo()
        typer.echo("Make sure Ollama is installed and running (e.g. 'ollama serve').")
        typer.echo(f"OLLAMA_HOST={config.ollama_host}")
        raise typer.Exit(code=1)
    except OllamaModelNotFoundError as e:
        typer.secho(str(e), fg=typer.colors.RED)
        typer.echo()
        typer.echo("Set OLLAMA_MODEL (e.g. in .env) to one of the installed models,")
        typer.echo(f"or pull it with: ollama pull {model}")
        raise typer.Exit(code=1)
    return ollama_client


@app.command()
def describe(
    model: str | None = typer.Option(
        None, "--model", help="Ollama model to write with (default: OLLAMA_MODEL)."
    ),
    limit: int | None = typer.Option(
        None, "--limit", min=1, help="Describe at most this many chunks, e.g. for a try."
    ),
) -> None:
    """Describe code that has no description yet, with the local Ollama model.

    rdkit-rag ships descriptions for the RDKit code they were written for,
    so this is only needed for newer code (or another repository). It can be
    stopped at any time and continues where it stopped. Run `rdkit-rag index`
    afterwards to embed the new descriptions.
    """
    config = get_config()
    try:
        chunks = load_chunks(config.chunks_path)
    except (OSError, ValueError) as e:
        typer.secho(f"Could not read the index: {e}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    if not chunks:
        typer.secho("No index yet: run `rdkit-rag index <repo>` first.", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    if not config.use_descriptions:
        typer.secho(
            "RDKIT_RAG_DESCRIPTIONS is off: `index` will not use these descriptions.",
            fg=typer.colors.YELLOW,
        )

    todo = chunks_to_describe(chunks, available_descriptions(config))
    if not todo:
        typer.echo("Every implementation chunk already has a description.")
        return
    total = len(todo)
    if limit is not None:
        todo = todo[:limit]

    model = model or config.ollama_model
    ollama_client = _available_ollama(config, model)
    typer.echo(f"{total:,} chunks have no description; describing {len(todo):,} with {model}.")
    typer.echo(f"Writing to {config.descriptions_path} (safe to stop and run again).")

    start = time.perf_counter()

    def progress(done: int) -> None:
        if done % 25 and done != len(todo):
            return
        rate = (time.perf_counter() - start) / done
        left = (len(todo) - done) * rate / 60
        typer.echo(f"{done:,}/{len(todo):,}  {rate:.1f} s each, about {left:.0f} min left")

    try:
        written = generate_descriptions(todo, ollama_client, config.descriptions_path, progress)
    except OllamaRequestError as e:
        typer.secho(str(e), fg=typer.colors.RED)
        typer.echo("The descriptions written so far are kept; run `describe` again to continue.")
        raise typer.Exit(code=1)
    except KeyboardInterrupt:
        typer.echo()
        typer.echo("Stopped. The descriptions written so far are kept.")
        raise typer.Exit(code=130)

    typer.echo()
    typer.echo(f"Wrote {written:,} descriptions.")
    metadata = load_metadata(config.metadata_path)
    repo = metadata.repository_path if metadata else "<repo>"
    typer.echo(f"Embed them with: rdkit-rag index {repo}")


@app.command()
def search(
    query: str = typer.Argument(..., help="Natural-language search query."),
    top_k: int = typer.Option(8, "--top-k", min=1, help="Number of results to return."),
    mode: SearchMode = typer.Option(SearchMode.hybrid, "--mode", help=MODE_HELP),
    project: str | None = typer.Option(None, "--project", help=PROJECT_HELP),
) -> None:
    """Search the indexed repository with a natural-language query."""
    config = get_config()
    try:
        results = _Searcher(config).search(query, top_k=top_k, mode=mode.value, project=project)
    except (EmptyIndexError, CorruptIndexError, ValueError) as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(code=1)

    if not results:
        typer.echo("No results found.")
        return

    for rank, result in enumerate(results, start=1):
        chunk = result.chunk
        typer.echo("-" * 60)
        typer.echo()
        typer.echo(f"{rank}. {_describe_score(result)}")
        typer.echo()
        typer.echo("File:")
        typer.echo(chunk.file_path)
        typer.echo()
        typer.echo("Symbol:")
        typer.echo(chunk.symbol_name or "(none)")
        typer.echo()
        for line in describe_pair(result):
            typer.echo(line)
            typer.echo()
        typer.echo("Lines:")
        typer.echo(f"{chunk.start_line}-{chunk.end_line}")
        typer.echo()
        typer.echo("Content:")
        typer.echo()
        typer.echo(chunk.content)
        typer.echo()
    typer.echo("-" * 60)


@app.command()
def projects() -> None:
    """List the projects indexed next to RDKit and how much RDKit they use."""
    metadata = load_metadata(get_config().metadata_path)
    if metadata is None or not metadata.projects:
        typer.echo("No projects. Add one with: rdkit-rag index <rdkit> --with <project>")
        return
    retriever = _loaded_retriever()
    users = Counter(retriever.chunks[i].project for i in retriever.usage.uses)
    for name, info in metadata.projects.items():
        commit = f" at {info.commit[:12]}" if info.commit else ""
        typer.echo(f"{name}: {info.path}{commit}")
        typer.echo(f"  {info.num_chunks:,} chunks, {users[name]:,} use RDKit")


def _loaded_retriever() -> Retriever:
    retriever = Retriever(get_config())
    try:
        _ = retriever.chunks
    except (EmptyIndexError, CorruptIndexError, ValueError) as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(code=1)
    return retriever


@app.command()
def uses(
    what: str = typer.Argument(
        ..., help="An RDKit function (MolToSmiles) or a concept (canonicalization)."
    ),
    project: str | None = typer.Option(None, "--project", help="Look only in this project."),
) -> None:
    """Find where your projects use an RDKit function or a concept.

    Found from the imports and calls in the code, not by similarity, so the
    list is complete except for methods of RDKit objects, `import *`, and
    RDKit modules re-exported by a project.
    """
    retriever = _loaded_retriever()
    usage = retriever.usage
    try:
        scope = retriever.scope(project)
    except ValueError as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(code=1)
    ids: set[str] = set()
    found = usage.users_of_name(what)
    if not found and retriever.concepts is not None:
        ontology = retriever.concepts.ontology
        named = [ontology.concepts[what]] if what in ontology.concepts else ontology.focus(what)
        ids = {i for c in named for i in ontology.with_narrower(c.id)}
        if named:
            typer.echo(f"Concept: {', '.join(c.label for c in named)}")
        found = usage.users_of_concepts(ids)
    found = [i for i in found if scope is None or i in scope]
    if not found:
        typer.echo(f"No project code found that uses {what!r}.")
        raise typer.Exit(code=1)
    current = None
    for i in found:
        chunk = retriever.chunks[i]
        if chunk.project != current:
            current = chunk.project
            typer.echo()
            typer.secho(str(current), bold=True)
        names = usage.names_for(i, what, ids)
        where = f"{chunk.file_path}:{chunk.start_line}-{chunk.end_line}"
        typer.echo(f"  {where}  {chunk.symbol_name or '(top level)'}")
        typer.echo(f"      {', '.join(names)}")
    typer.echo()
    typer.echo(f"{len(found)} place{'' if len(found) == 1 else 's'}")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Natural-language question."),
    top_k: int = typer.Option(6, "--top-k", min=1, help="Number of chunks to retrieve."),
    mode: SearchMode = typer.Option(SearchMode.hybrid, "--mode", help=MODE_HELP),
    show_context: bool = typer.Option(
        False, "--show-context", help="Print the retrieved context sent to Ollama."
    ),
    project: str | None = typer.Option(None, "--project", help=PROJECT_HELP),
) -> None:
    """Answer a question about the repository using retrieved code + Ollama."""
    config = get_config()
    ollama_client = _available_ollama(config, config.ollama_model)

    try:
        result = answer_question(
            question,
            _Searcher(config),
            ollama_client,
            top_k=top_k,
            mode=mode.value,
            project=project,
        )
    except (EmptyIndexError, CorruptIndexError, OllamaRequestError, ValueError) as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(code=1)

    if show_context:
        typer.echo("CONTEXT")
        typer.echo()
        typer.echo(result.context)
        typer.echo()

    typer.echo("ANSWER")
    typer.echo()
    typer.echo(result.answer)
    typer.echo()
    typer.echo("SOURCES USED")
    typer.echo()
    for i, source in enumerate(result.sources, start=1):
        typer.echo(f"{i}. {source}")
    typer.echo()
    typer.echo("CITATION CHECK")
    typer.echo()
    for line, problem in describe_citations(result.citations):
        typer.secho(line, fg=typer.colors.YELLOW if problem else None)


@app.command()
def serve(
    port: int = typer.Option(
        DEFAULT_PORT, "--port", min=0, max=65535, help="Port on 127.0.0.1 to listen on."
    ),
) -> None:
    """Keep the index and embedding model loaded for fast search and ask.

    While the server runs, `search` and `ask` use it automatically and skip
    the ~5 s start-up of loading the embedding model.
    """
    config = get_config()
    service = SearchService(config)
    # Take the port first, so a second server fails before the slow load.
    # Requests wait until serve_forever() starts.
    try:
        server = make_server(service, port)
    except OSError as e:
        typer.secho(f"Cannot listen on port {port}: {e}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    typer.echo("Loading the index and the embedding model...")
    try:
        chunks = service.warm_up()
    except (EmptyIndexError, CorruptIndexError) as e:
        server.server_close()
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(code=1)

    url = make_server_url(server.server_address[1])
    typer.echo(f"Serving {chunks:,} chunks from {config.data_dir.resolve()}/ at {url}")
    if port != DEFAULT_PORT:
        typer.echo(f"Set RDKIT_RAG_SERVER={url} for search and ask to use it.")
    typer.echo("Press Ctrl-C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        typer.echo()
    finally:
        server.server_close()


ontology_app = typer.Typer(help="Browse, check and export the ontology of RDKit's concepts.")
app.add_typer(ontology_app, name="ontology")

ONTOLOGY_HELP = "Ontology file (TOML). Default: the one shipped for RDKit."


def _load_ontology(path: Path | None):
    try:
        return load_ontology(path)
    except OntologyError as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(code=1)


def _index_chunks() -> list:
    try:
        return load_chunks(get_config().chunks_path)
    except (OSError, ValueError) as e:
        typer.secho(f"Could not read the index: {e}", fg=typer.colors.RED)
        raise typer.Exit(code=1)


@ontology_app.command("show")
def ontology_show(
    about: str = typer.Argument(..., help="A concept id, or any question or phrase."),
) -> None:
    """Show the concepts a phrase names, how they relate, and their code."""
    ontology = _load_ontology(None)
    if about in ontology.concepts:
        found = [ontology.concepts[about]]
    else:
        found = ontology.focus(about)
    if not found:
        typer.echo("No concept found.")
        raise typer.Exit(code=1)
    for c in found:
        typer.secho(f"{c.label} ({c.id}, {c.kind})", bold=True)
        typer.echo(f"  {c.definition}")
        rows = {
            "also called": c.synonyms,
            "is a": c.broader,
            "kinds": ontology.narrower.get(c.id, ()),
            "part of": c.part_of,
            "parts": [o.id for o in ontology.concepts.values() if c.id in o.part_of],
            "requires": c.requires,
            "takes": c.input,
            "produces": c.output,
            "related": sorted(ontology.related(c.id)),
            "code": [format_location(t) for t in ontology.implementations(c.id)],
            "api": c.api,
            "see also": c.close_match + c.related_match,
        }
        for name, values in rows.items():
            if values:
                typer.echo(f"  {name + ':':<13}{', '.join(values)}")
        typer.echo()


@ontology_app.command("check")
def ontology_check(path: Path | None = typer.Argument(None, help=ONTOLOGY_HELP)) -> None:
    """Check that the ontology is consistent and, if there is an index, that
    the code it names exists."""
    ontology = _load_ontology(path)
    problems = ontology.problems()
    for problem in problems:
        typer.secho(problem, fg=typer.colors.RED)
    chunks = _index_chunks()
    connected = ConceptIndex(ontology, chunks)
    missing = connected.missing() if chunks else []
    missing_api = connected.missing_api() if chunks else []
    for concept_id, target in missing:
        typer.secho(
            f"Warning: {concept_id}: no indexed chunk matches {format_location(target)}",
            fg=typer.colors.YELLOW,
        )
    for concept_id, name in missing_api:
        typer.secho(f"Warning: {concept_id}: RDKit has no {name}", fg=typer.colors.YELLOW)
    typer.echo(
        f"{len(ontology.concepts)} concepts, {len(problems)} problems, "
        + (
            f"{len(missing)} missing code locations, {len(missing_api)} missing names"
            if chunks
            else "code not checked (no index)"
        )
    )
    if problems:
        raise typer.Exit(code=1)


@ontology_app.command("export")
def ontology_export(
    output: Path = typer.Argument(..., help="Turtle file to write, e.g. rdkit.ttl."),
    code: bool = typer.Option(
        False,
        "--code",
        help="Also export the indexed functions, their Python names, and the "
        "documentation and tests that mention them, and what your projects use.",
    ),
) -> None:
    """Write the ontology as RDF (Turtle, using SKOS and OWL)."""
    parts = [*ontology_to_turtle(_load_ontology(None))]
    if code:
        chunks = _index_chunks()
        if not chunks:
            typer.secho("No index yet: run `rdkit-rag index <repo>` first.", fg=typer.colors.RED)
            raise typer.Exit(code=1)
        definitions = DefinitionIndex(chunks)
        usage = UsageIndex(chunks, definitions, ConceptIndex(_load_ontology(None), chunks))
        parts += code_to_turtle(chunks, definitions, usage)
    try:
        with atomic_write(output) as f:
            f.writelines(parts)
    except OSError as e:
        typer.secho(f"Cannot write {output}: {e}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    typer.echo(f"Wrote {output}")


class EvalMode(str, Enum):
    all = "all"
    hybrid = "hybrid"
    vector = "vector"
    keyword = "keyword"


@app.command("eval")
def eval_command(
    questions: Path | None = typer.Argument(
        None,
        help="Question set (TOML) with the known relevant locations. "
        "Default: the built-in RDKit set.",
    ),
    mode: EvalMode = typer.Option(
        EvalMode.all, "--mode", help="Search mode to evaluate, or 'all' to compare them."
    ),
    k: list[int] = typer.Option(
        [1, 5, 10], "--k", min=1, help="Cut-offs for Recall@k (repeatable)."
    ),
    details: bool = typer.Option(
        False, "--details", help="Show the rank of the first relevant result per question."
    ),
    output: Path | None = typer.Option(
        None, "--output", help="Also write the full results as JSON to this file."
    ),
    project: str | None = typer.Option(None, "--project", help=PROJECT_HELP),
) -> None:
    """Measure retrieval quality (Recall@k, MRR) on a fixed question set."""
    questions_path = questions if questions is not None else default_questions_path()
    try:
        question_set = load_questions(questions_path)
    except QuestionSetError as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(code=1)

    # Fail on an unusable --output now, not after a possibly long run.
    if output is not None:
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            typer.secho(f"Cannot write results to {output}: {e}", fg=typer.colors.RED)
            raise typer.Exit(code=1)

    config = get_config()
    retriever = Retriever(config)
    try:
        chunks = retriever.chunks
    except (EmptyIndexError, CorruptIndexError) as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(code=1)

    metadata = load_metadata(config.metadata_path)
    index_commit = metadata.repository_commit if metadata else None
    if question_set.commit and index_commit and not same_commit(index_commit, question_set.commit):
        typer.secho(
            f"Note: the index is of commit {index_commit[:12]}, but the question "
            f"set was checked against {question_set.commit[:12]}.",
            fg=typer.colors.YELLOW,
        )
    for qid, target in missing_targets(chunks, question_set):
        where = f"{target.file}" + (f" ({target.symbol})" if target.symbol else "")
        typer.secho(f"Warning: {qid}: no indexed chunk matches {where}", fg=typer.colors.YELLOW)

    modes = ["hybrid", "vector", "keyword"] if mode is EvalMode.all else [mode.value]
    ks = tuple(sorted(set(k)))
    reports = []
    try:
        for m in modes:
            reports.append(evaluate(retriever, question_set, m, ks, project))
    except (CorruptIndexError, ValueError) as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(code=1)

    counts: dict[str, int] = {}
    for q in question_set.questions:
        counts[q.category] = counts.get(q.category, 0) + 1
    summary = ", ".join(f"{n} {name}" for name, n in sorted(counts.items()))
    typer.echo()
    typer.echo(f"{len(question_set.questions)} questions ({summary})")
    typer.echo()

    header = f"{'mode':<20}" + "".join(f"{'R@' + str(x):>8}" for x in ks) + f"{'MRR':>8}"
    typer.echo(header)
    typer.echo("-" * len(header))

    def row(label: str, scores) -> str:
        cells = "".join(f"{scores.recall[x]:>8.2f}" for x in ks)
        return f"{label:<20}{cells}{scores.mrr:>8.2f}"

    for report in reports:
        typer.echo(row(report.mode, report.overall))
        if len(report.by_category) > 1:
            for name, scores in report.by_category.items():
                typer.echo(row(f"  {name}", scores))
    typer.echo()
    typer.echo(f"MRR is computed over the top {ks[-1]} results.")

    if details:
        typer.echo()
        typer.echo(f"{'question':<30}{'category':<12}" + "".join(f"{m:>9}" for m in modes))
        for q in question_set.questions:
            ranks = "".join(f"{(str(r.ranks[q.id]) if r.ranks[q.id] else '-'):>9}" for r in reports)
            typer.echo(f"{q.id:<30}{q.category:<12}{ranks}")

    if output is not None:
        payload = {
            "questions": "built-in" if questions is None else str(questions),
            "question_set_commit": question_set.commit,
            "index_commit": index_commit,
            "embedding_model": metadata.embedding_model if metadata else None,
            "ks": list(ks),
            "results": [report_to_dict(r) for r in reports],
        }
        try:
            output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as e:
            typer.secho(f"Cannot write results to {output}: {e}", fg=typer.colors.RED)
            raise typer.Exit(code=1)
        typer.echo(f"Results written to {output}")


if __name__ == "__main__":
    app()
