# rdkit-rag

[![tests](https://github.com/guillaume-osmo/rdkit-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/guillaume-osmo/rdkit-rag/actions/workflows/tests.yml)

rdkit-rag is a local question-answering tool for the
[RDKit](https://github.com/rdkit/rdkit) cheminformatics codebase. RDKit is a
large mix of C++ and Python, about 2,200 source and doc files, and it's hard
to find where a feature is implemented: `grep` only finds exact words, and the
whole repo is far too big to paste into an AI model. rdkit-rag splits the code
into meaningful pieces (Python functions via the `ast` module, C++ functions
via signature and brace matching, docs by section). It turns each piece into
an embedding vector stored on disk, and when you ask a question in plain
English it finds the most relevant pieces by cosine similarity. A local LLM
running in [Ollama](https://ollama.com) then answers from that code and cites
the exact files and line numbers it used. Everything runs on your own machine
with no API keys or cloud services. Developers can explore an unfamiliar
codebase in natural language and check every claim against the real source.

rdkit-rag is an independent project, not part of RDKit.

This is a fork of [rezabagher/rdkit-rag](https://github.com/rezabagher/rdkit-rag)
that adds an ontology of RDKit's concepts and support for projects that use RDKit.

This is a beta release (0.1). It favors simplicity and readability over
completeness - see [Current limitations](#current-limitations).

## Architecture

Indexing runs once, then again after each `git pull`; queries read the
stored index. GitHub renders the diagram below; elsewhere it shows as
Mermaid source.

```mermaid
flowchart TD
    subgraph indexing["Indexing: rdkit-rag index"]
        repo[("RDKit repository")]
        scan["Scanner<br/>.py, .cpp/.cc/.cxx/.h/.hpp, .md/.rst<br/>skips git-ignored, binary and over-1-MB files"]
        chunk["Chunker<br/>Python: ast functions and classes<br/>C/C++: signature + brace matching<br/>docs: sections; fallback: line windows"]
        ctx["Contextual text<br/>file, language, symbol, line range,<br/>plain-English description (code only) + content"]
        cache{"Same text embedded<br/>in the previous index?<br/>(SHA-256 of the text)"}
        reuse["Reuse the stored vector"]
        embed["Embed with sentence-transformers<br/>(BGE, new or changed chunks only)"]
        bm25build["Build BM25 index<br/>code-aware tokens + stemming<br/>test files weighted x0.5"]
        store[("Local index in .data/<br/>chunks.jsonl, embeddings.npy,<br/>bm25_weights.npz, bm25_vocab.json,<br/>index_metadata.json (model, git commit)")]
        repo --> scan --> chunk --> ctx --> cache
        cache -- yes --> reuse --> store
        cache -- no --> embed --> store
        chunk --> bm25build --> store
    end

    subgraph retrieval["Retrieval: hybrid search"]
        question["Question"]
        qemb["Embed the query<br/>(same model as the index,<br/>BGE query instruction)"]
        cosine["Cosine similarity<br/>top 50 chunks"]
        qtok["Tokenize the query<br/>(same tokenizer as the index)"]
        bm25["BM25 scoring<br/>top 50 chunks"]
        rrf["Reciprocal rank fusion<br/>score = sum of 1 / (60 + rank)"]
        concepts["Ontology<br/>concepts named in the question -><br/>the code that implements them, fused in"]
        links["Definition links<br/>code names mentioned in the top 3<br/>doc/header results -> the chunks<br/>that define them, fused in"]
        topk["Top-k chunks<br/>file, symbol, lines"]
        question --> qemb --> cosine --> rrf
        question --> qtok --> bm25 --> rrf
        rrf --> links --> topk
        question --> concepts --> topk
    end

    store -. embeddings .-> cosine
    store -. BM25 weights .-> bm25
    store -. symbol names .-> links

    topk --> searchout["search: print the chunks<br/>(default top 8)"]
    topk --> context["ask: context from the top 6<br/>(at most 12,000 characters)"]
    context --> llm["Ollama (local LLM)"]
    llm --> answer["Answer + cited sources<br/>file:start-end"]
    topk --> evalout["eval: Recall@k and MRR<br/>on 45 labelled RDKit questions"]
```

`--mode vector` and `--mode keyword` use only one branch of the retrieval
step, without fusion, definition links or the ontology; keyword mode never loads the
embedding model.

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com) installed and running locally (only needed
  for `rdkit-rag ask` - not for `index` or `search`)
- A local clone of the RDKit repository (or any codebase, really)

## Installation

```bash
pip install "git+https://github.com/guillaume-osmo/rdkit-rag.git"
```

This installs the `rdkit-rag` CLI along with its runtime dependencies
(`typer`, `pydantic`, `sentence-transformers`, `numpy`, `scipy`, `ollama`,
`python-dotenv`). A separate virtual environment is best, because
`sentence-transformers` brings in PyTorch. To update to the latest version,
add `--force-reinstall --no-deps`.

To change the code or run the tests, install from a clone instead:

```bash
git clone https://github.com/guillaume-osmo/rdkit-rag.git
cd rdkit-rag
pip install -e ".[dev]"
```

Without an NVIDIA GPU, install the CPU-only build of PyTorch first; it is
about 2 GB smaller than the default:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Ollama setup

1. Install Ollama: https://ollama.com/download
2. Start the server (usually automatic after install, or run `ollama serve`).
3. Pull a model, e.g.:

   ```bash
   ollama pull qwen3:8b
   ```

4. Make sure `OLLAMA_MODEL` (see below) matches the model you pulled.

`rdkit-rag ask` checks that Ollama is reachable and that the configured
model (exact tag, e.g. `qwen3:8b` is not satisfied by `qwen3:1.7b`) is available before doing any retrieval work, and prints a clear
error if not. `rdkit-rag index` and `rdkit-rag search` don't need Ollama
at all.

## Configuration

Copy `.env.example` to `.env` and adjust as needed:

```bash
cp .env.example .env
```

```ini
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5   # any sentence-transformers model
OLLAMA_MODEL=qwen3:8b                    # any model you've `ollama pull`ed
OLLAMA_HOST=http://localhost:11434       # default Ollama host
```

No API keys are required anywhere.

## Usage

### 1. Index a repository

```bash
rdkit-rag index /path/to/rdkit
```

This scans supported files, chunks them, generates embeddings, and stores
everything under `.data/` in the current directory. If the target is a git
checkout, git-ignored files are skipped (e.g. the third-party sources RDKit's
CMake build downloads into `External/`).

#### Keeping the index up to date

RDKit changes every day, but you never need to rebuild from scratch. After
`git pull` (or checking out another branch), run the same command again:

```bash
rdkit-rag index /path/to/rdkit
```

Re-running re-chunks the repository (a few seconds) and reuses the stored
embedding of every chunk whose text didn't change. Only new or changed code
is embedded, which is the slow part. Deleted files drop out of the index. The
result is the same as a full rebuild. The output shows what happened, e.g.
`Updated: 37 new/changed chunks embedded, 24,967 reused`, and the index
records the git commit it was built from.

To update automatically after every pull or merge, add a `post-merge` hook to
your RDKit checkout (`/path/to/rdkit/.git/hooks/post-merge`, made executable
with `chmod +x`):

```sh
#!/bin/sh
cd /path/to/rdkit-rag && rdkit-rag index /path/to/rdkit
```

To ignore the stored embeddings and re-embed everything:

```bash
rdkit-rag index /path/to/rdkit --force
```

Changing `EMBEDDING_MODEL` triggers a full re-embed automatically.

#### Descriptions of the code

Questions use chemistry words ("octanol-water partition coefficient"), the
code uses identifiers (`MolLogP`), so meaning-based search often misses the
code that answers a question. `index` therefore embeds each implementation
chunk (C++ and Python code, not headers, docs or tests) together with a
one- or two-sentence plain-English description of what it does. The
descriptions only change what is embedded: search results, the keyword
index and the context `ask` sends to the model show the code itself.

rdkit-rag ships descriptions for 14,157 chunks of RDKit master at commit
`1e3589427` (10 December 2026) with rdkit/rdkit#9528 applied, written by
`qwen3:1.7b` (in `src/rdkit_rag/data/descriptions.jsonl.gz`, with the
prompt in its first line), so they need no waiting and no LLM. The file's
header names the commit they were written from, `bbed0a858`: a merge of
that master commit into the rdkit/rdkit#9528 branch, which changes 6 files.
Code that changed since that commit has no shipped description and is
embedded without one. To describe it with your local Ollama model, then
embed the new descriptions:

```bash
rdkit-rag describe            # about 1.5 s per chunk with qwen3:1.7b on a GTX 1650 Ti
rdkit-rag index /path/to/rdkit
```

`describe` writes to `.data/descriptions.jsonl`, can be stopped at any time
and continues where it stopped; `--limit 50` describes only 50 chunks, and
`--model` picks another Ollama model. Descriptions are looked up by file,
symbol and code (not line numbers), so they survive edits elsewhere in the
file. Set `RDKIT_RAG_DESCRIPTIONS=off` to embed the code alone.

Upgrading from an index built without descriptions: the next `index`
re-embeds the ~12,000 described chunks once (about 11 minutes on a GTX 1650
Ti) and reuses the rest.

### 2. Search (no LLM required)

```bash
rdkit-rag search "Where is molecule sanitization implemented?"
rdkit-rag search "How are SMILES parsed?" --top-k 5
```

Prints the top matching chunks with file, symbol, and line-range info plus
the chunk content.

By default search is **hybrid**: it ranks chunks both by meaning (cosine
similarity of embeddings) and by keywords (BM25), then merges the two
rankings with reciprocal rank fusion. Each result shows its rank in both,
e.g. `(vector #4, keyword #1)`. Use `--mode` to pick one method:

```bash
rdkit-rag search "MolToSmiles" --mode keyword   # exact names; fast, no embedding model
rdkit-rag search "how are rings perceived" --mode vector
```

Hybrid search also follows **definition links**. A plain-English question
is often matched best by text that explains the concept, such as a section
of the RDKit Book or a commented declaration in a header, while the code
that implements it uses different words. Those texts name the functions
involved, so the code names mentioned in the top 3 documentation and header
results (e.g. `findSSSR`, `SanitizeMol`) are looked up among the indexed
definitions, and the defining chunks are merged into the ranking. Such
results are marked, e.g. `(defines FastFindRings in
Docs/Book/RDKit_Book.rst)`. Only names that look like code (camelCase or
snake_case) are followed, and declarations in headers and test code are
skipped as targets.

Documentation often uses the Python name of a C++ function. Those names are
looked up through the Python registrations in RDKit's `Wrap/` (Boost.Python)
and `nbWrap/` (nanobind) directories: `python::def("GetSSSR", getSSSR, ...)`
binds `GetSSSR` to a wrapper function, and the wrapper's body calls
`MolOps::findSSSR`, so a doc that mentions `GetSSSR` links to `findSSSR` in
`FindRings.cpp`. C++ code spelled exactly like the Python name
(`MolFromSmarts`) is used directly. C++ code whose name differs only in case
is used when there is no binding (`SanitizeMol` -> `MolOps::sanitizeMol`),
but not instead of one: `HasSubstructMatch` links to `SubstructMatch`, not
to a `hasSubstructMatch` helper in `RascalMCES.cpp`.

Finally, it recognizes the **concepts** a question names and merges the code
that implements them into the ranking, marked `(implements LogP)`; see
[the ontology](#6-the-ontology).

The Python/C++ mapping is shown with every result, in all search modes and in the
context `ask` sends to the model. C++ code bound to Python lists its Python
names, and a wrapper function names the implementation it calls:

```text
File:
Code/GraphMol/Wrap/MolOps.cpp

Symbol:
getSSSR

Python:
GetSSSR

Calls:
findSSSR (Code/GraphMol/FindRings.cpp:790-798)
```

The keyword index is code-aware: identifiers are matched whole and by their
camelCase / snake_case parts (`MolToSmiles` also matches "smiles"), related
word forms are merged (kekulization / kekulize), and test files are ranked
below implementation files that use the same words. It is built during
`rdkit-rag index`; indexes made with older versions get it built
automatically, in a few seconds, on first search.

`ask` accepts the same `--mode` option.

### 3. Ask a question (uses Ollama)

```bash
rdkit-rag ask "How does RDKit sanitize a molecule?"
rdkit-rag ask "How does RDKit sanitize a molecule?" --top-k 8 --show-context
```

Retrieves relevant chunks, builds a bounded context window, sends it to the
local Ollama model along with the question, and prints the answer followed
by the exact sources it was grounded in and a check of the answer's
citations:

```
ANSWER

RDKit sanitization is handled primarily by ... [Code/GraphMol/MolOps.cpp:123-180]
... [Code/GraphMol/Chirality.cpp:10-40]

SOURCES USED

1. Code/GraphMol/MolOps.cpp:123-180
2. Code/GraphMol/testMolOps.cpp:45-90

CITATION CHECK

1 of 2 citations do not clearly point to code the model was shown:
- Code/GraphMol/Chirality.cpp:10-40 (file not in context)
```

The citation check compares every `file:lines` reference in the answer with
the chunks in the context. A citation of a file the model wasn't shown, or of
lines outside the chunks it saw, is listed, since that part of the answer
can't have come from the retrieved code. So is a shortened path such as
`MolOps.cpp` that fits several files in the context. Paths written with a
repository URL or `../` in front are matched to the indexed file, and line
numbers can be written as `12-40`, `L12-L40` or `#L12`. When the last source is
cut to fit the context, its line range is shortened to the lines the model
was actually shown. With `qwen3:1.7b` on the 30
built-in concept questions, 21 answers cited code and 35 of their 39
citations pointed to code the model was shown.

### 4. Faster searches with a server (optional)

Most of the ~6 s a `search` takes is loading PyTorch and the embedding
model; the search itself takes about 0.05 s. To pay that cost once, keep a
server running in another terminal:

```bash
rdkit-rag serve
```

While it runs, `search` and `ask` use it automatically (a search then takes
about 0.5 s, most of it Python start-up), and fall back to searching
in-process when it isn't running. The server listens on 127.0.0.1 only,
port 8765 by default (`--port`; then set `RDKIT_RAG_SERVER` to its URL, or
`RDKIT_RAG_SERVER=off` to never use a server). It is only used for the
index directory it serves, and it reloads the index after
`rdkit-rag index` rewrites it.

### 5. Measure retrieval quality

```bash
rdkit-rag eval                 # all three search modes side by side
rdkit-rag eval --mode hybrid --details
rdkit-rag eval --output results.json
```

The built-in question set (`src/rdkit_rag/data/rdkit_questions.toml`,
installed with the package) holds 45 questions about RDKit, each with the
file (and usually the function) where the answer is implemented, checked
against a pinned RDKit commit. `rdkit-rag eval` runs them through search and
reports Recall@k (share of questions with a relevant chunk in the top k) and
MRR (mean reciprocal rank of the first relevant chunk), overall and per
category:

- **concept**: plain-English questions with no code names
  ("How are tautomers enumerated?")
- **identifier**: questions that name the function ("Where is sanitizeMol
  implemented?")

Only the primary implementation counts as relevant; a header, wrapper or
documentation hit counts as a miss, so the scores are a lower bound. It warns
if a listed location is missing from the index (e.g. after RDKit renamed a
file).

Baseline (RDKit `ce08c344e`, `BAAI/bge-base-en-v1.5`, full results in
`eval/baseline.json`). To reproduce it, index that RDKit commit with
`EMBEDDING_MODEL=BAAI/bge-base-en-v1.5`; the default `bge-small` model gives
different vector and hybrid scores (keyword scores don't depend on the
model):

| mode    | R@1  | R@5  | R@10 | MRR  | concept R@10 | identifier R@10 |
|---------|------|------|------|------|--------------|-----------------|
| hybrid  | 0.51 | 0.64 | 0.73 | 0.57 | 0.63         | 0.93            |
| vector  | 0.31 | 0.56 | 0.64 | 0.41 | 0.53         | 0.87            |
| keyword | 0.29 | 0.40 | 0.49 | 0.35 | 0.30         | 0.87            |

Definition links (see [search](#2-search-no-llm-required)) raised hybrid
concept R@10 from 0.27 to 0.43 and MRR from 0.14 to 0.30; following Python
names through their bindings then raised them to 0.50 and 0.34. Because
these methods were chosen while looking at these 45 questions, each was then
checked once on 18 new concept questions written afterwards
(`eval/heldout_questions.toml`, results in `eval/heldout_results.json`).
There, definition links raised hybrid R@10 from 0.33 to 0.44 and MRR from
0.11 to 0.32; the Python bindings raised MRR to 0.37, with R@10 unchanged.

[Descriptions of the code](#descriptions-of-the-code) then raised hybrid
MRR from 0.50 to 0.57 (concept R@10 0.50 to 0.63) and, on the held-out
questions, MRR from 0.37 to 0.51 and R@10 from 0.44 to 0.67. On the held-out
set 6 questions moved up and none down; on the built-in set 10 moved up and
5 down, two of them out of the top 10 (`circular-fp`, and the identifier
question `MaxMinPicker`, which fell from rank 4). Adding the descriptions to
the keyword index as well helped the built-in questions more but lowered
held-out MRR, so they are only embedded. These numbers are for
`bge-base-en-v1.5`; the gain with the default `bge-small` has not been
measured. On RDKit master `1e3589427` (with rdkit/rdkit#9528), with the
shipped descriptions, the built-in questions give hybrid MRR 0.58 and R@10
0.73 (concept R@10 0.63, identifier 0.93), and the held-out questions MRR
0.56 and R@10 0.72.
The questions were checked against `ce08c344e`, so the table above uses
that commit.

```bash
rdkit-rag eval eval/heldout_questions.toml
```

The [ontology](#6-the-ontology) was then measured on 40 further concept
questions (`eval/blind_questions.toml`). An AI model wrote them from the RDKit
source, and they were not looked at until the ontology and the ranking were
finished. Hybrid search on RDKit `ce08c344e`:

| 40 blind questions  | R@1  | R@5  | R@10 | MRR  |
|---------------------|------|------|------|------|
| bge-small, without  | 0.33 | 0.60 | 0.70 | 0.43 |
| bge-small, with     | 0.42 | 0.70 | 0.85 | 0.55 |
| bge-base, without   | 0.28 | 0.53 | 0.75 | 0.38 |
| bge-base, with      | 0.42 | 0.72 | 0.85 | 0.57 |

With `bge-small`, 13 questions moved up and 7 down; with `bge-base`, 16 up and
7 down, all by one place except one that left the top 10 (from rank 9). More
than half of these questions are labelled with a file rather than a function,
which is easier to hit.

The older question sets rise more: built-in MRR 0.51 -> 0.79 with `bge-small`
and 0.57 -> 0.76 with `bge-base`, held-out 0.50 -> 0.77 and 0.50 -> 0.65. But
their questions were known when the ontology was written, so those numbers are
too optimistic; use the blind ones. For the same reason, the 40 questions are
no longer blind for any later change.

To evaluate another codebase, write a question set in the same format and
pass its path: `rdkit-rag eval my_questions.toml`.

### 6. The ontology

`src/rdkit_rag/data/ontology.toml` describes 233 cheminformatics concepts:
what they are called, how they relate, and which RDKit code implements them.

```toml
[[concept]]
id = "smiles-parsing"
kind = "process"
label = "SMILES parsing"
definition = "Turning a SMILES string into a molecule."
synonyms = ["parse smiles", "read smiles", "molecule from smiles"]
broader = ["parsing"]
input = ["smiles"]
output = ["molecule"]
code = ["Code/GraphMol/SmilesParse/SmilesParse.cpp", ...]
api = ["MolFromSmiles", "SmilesToMol", ...]
```

A concept is an entity, a representation, a process, a property or a resource.
The relations are `broader`, `part_of`, `requires`, `input`, `output` and
`related`, and `close_match` / `related_match` point to terms of the public
ontologies CHEMINF and EDAM.

```bash
rdkit-rag ontology show "octanol-water partition coefficient"
rdkit-rag ontology check                    # consistency, and that the code exists
rdkit-rag ontology export rdkit.ttl         # RDF (Turtle), using SKOS and OWL
rdkit-rag ontology export rdkit.ttl --code  # with functions, Python names, docs and tests
```

`check` reports unknown references, cycles, duplicate names, relations between
the wrong kinds of concept, and code and API names that are no longer in the
index. With
`--code` the export also has every indexed function, the Python names bound to
it, and the documentation and tests that mention it, about 100,000 statements
for RDKit. Load it in Protégé or a triple store, or query it with SPARQL.

`api` lists the names people call to use a concept, which often differ from the
code that implements it (`ETKDGv3`, `Chem.Mol`). They connect
[your projects](#7-projects-that-use-rdkit) to the concepts.

`RDKIT_RAG_ONTOLOGY=off` turns the ontology off in search. It is specific to
RDKit and has no effect on other codebases.

### 7. Projects that use RDKit

Index your own projects next to RDKit, to search them and to see where they use
which part of RDKit:

```bash
rdkit-rag index /path/to/rdkit --with /path/to/deepchem --with mine=/path/to/project
rdkit-rag index /path/to/rdkit                   # later: updates RDKit and the projects
rdkit-rag index /path/to/rdkit --without mine    # drops a project from the index
rdkit-rag projects                               # what is indexed
```

RDKit's own chunks and paths don't change; files of a project are listed as
`mine/src/tool.py`. Adding five projects (10,211 chunks) didn't make answers
about RDKit worse on any of the three question sets.

**Where is it used?** `uses` takes an RDKit function or a concept:

```bash
rdkit-rag uses GetMorganFingerprintAsBitVect
rdkit-rag uses kekulization
rdkit-rag uses "conformer generation" --project mine
```

```text
Concept: Kekulization

deepchem
  deepchem/deepchem/feat/molecule_featurizers/molgan_featurizer.py:122-175  MolGanFeaturizer._featurize
      rdkit.Chem.Kekulize
```

This is read from the code, not guessed by similarity: Python names are followed
through the file's imports, and C++ calls are matched by name in files that
include RDKit headers. Not found are methods of RDKit objects
(`mol.GetNumAtoms()`), `import *`, and RDKit modules that a project re-exports.
A concept includes its more specific ones. Over 196
local projects, the ontology knows a concept for 95% of the (project, RDKit name)
pairs; the names were chosen from the same projects, so expect less on others.

**Search and ask.** `search`, `ask` and `eval` take `--project NAME`,
`--project any` (all projects, not RDKit) or `--project rdkit`. Use it when the
question is about a project: RDKit is much larger and otherwise fills the
results. On 23 questions about four public projects, written by an AI model that
hadn't seen rdkit-rag (`eval/project_questions.toml`), hybrid search:

| searched in          | R@1  | R@5  | R@10 | MRR  |
|----------------------|------|------|------|------|
| everything (default) | 0.00 | 0.13 | 0.17 | 0.04 |
| `--project any`      | 0.13 | 0.30 | 0.43 | 0.21 |
| the right project    | 0.30 | 0.35 | 0.65 | 0.36 |

Project code has no shipped descriptions. `rdkit-rag describe` writes them with
your local Ollama model; how much that helps projects has not been measured.

`rdkit-rag ontology export --code` includes the projects (`rr:uses`,
`rr:usesConcept`), so SPARQL can ask which concepts two projects share.

## Running tests

```bash
pytest
```

The core functions also have versions in [Lean](https://lean-lang.org) with
proved properties (see [lean/README.md](lean/README.md)). If Lean is installed,
`pytest` checks the proofs and compares both versions on the same inputs;
otherwise those tests are skipped.

Tests use small fixture strings/files rather than the full RDKit repository,
and the embedding model is mocked in retrieval tests so no model download
is required to run the suite.

## Current limitations

- No reranking step after hybrid retrieval. On 40 blind plain-English
  questions, the implementing code is in the top 10 for 34.
- The ontology was written by an AI model (Claude) and checked by program, not
  by a cheminformatics expert. The checks find inconsistencies and missing
  code, not a wrong definition. It covers the main features of RDKit, not all.
- The shipped code descriptions were written by a small model
  (`qwen3:1.7b`) and are sometimes vague or wrong (one calls MCS "molecular
  connectivity search"). They only affect ranking, never what is shown as
  code, but a wrong one can push a result down.
- C/C++ chunking is heuristic (signature detection + brace counting), not a
  real parser. It handles typical function/method definitions well but can
  miss unusual formatting; it falls back to overlapping line-based chunks
  when it can't confidently find functions in a file.
- No call graph or cross-reference analysis.
- Python/C++ bindings are read with regular expressions over Boost.Python
  `def("Name", function)` registrations, not with a C++ parser. A Python name
  that several classes bind to different code (e.g. `GetNumAtoms`), or that
  is bound to a lambda, is not resolved.
- Which tests exercise which function is only known by name (in
  `rdkit-rag ontology export --code`), and not used in search.
- The index records which embedding model built it, and `search`/`ask`
  always embed queries with that model. Changing `EMBEDDING_MODEL` takes
  effect at the next `rdkit-rag index`, which then re-embeds everything.
- An edit near the top of a file shifts the line numbers of the chunks below
  it, and line numbers are part of the embedded text, so those chunks are
  re-embedded too. Updates stay per-file, never whole-repository.
- Designed for RDKit and a handful of projects on one machine, not for
  hundreds of repositories or many concurrent users.

See [ROADMAP.md](ROADMAP.md) for planned work.

## Contributing

Bug reports and pull requests are welcome; see
[CONTRIBUTING.md](CONTRIBUTING.md). Code is formatted and linted with
[Ruff](https://docs.astral.sh/ruff/) (`ruff format .`, `ruff check .`), and
CI checks both. Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## License

rdkit-rag is released under the BSD 3-Clause License, the same license as
RDKit. See [LICENSE](LICENSE).
