# Indic Recall

A retrieval layer for Indian languages that sits on top of
[Param 2 Embedding](https://huggingface.co/bharatgenai/Param2-Embedding-1.4B).
It combines the model's sense of meaning with a script-aware keyword index, and keeps working
when the model is down.

Independent project. Not affiliated with BharatGen.

## The problem

BharatGen's own results name retrieval as the gap: 89.9 on MTEB (Indic) retrieval against 94.7
for the leading, much larger model. Three kinds of query are hard for any embedding model:

- **Romanised text.** "chhatravritti ke liye aavedan" for "छात्रवृत्ति के लिए आवेदन"
- **Reference numbers.** Circular 017 and circular 071 look almost the same to a model
- **Exact names and terms**

The usual remedy is hybrid search with rank fusion (RRF). On cross-language questions it makes
results much worse, because it rewards the best keyword match even when that match is poor.

## What it does

| Risk | Handling |
|---|---|
| Hybrid search damages cross-language results | Fusion uses how much of the query was found, not its rank. No overlap means the model decides alone |
| Romanised queries | A shared sound key links Latin spelling to nine Indian scripts |
| Near-identical reference numbers | An exact match always wins |
| Same word typed differently (nukta, joiners, digits, chillu) | Normalised before indexing |
| Query instruction silently missing | Queries and documents use separate methods, and `doctor` tests that the server applies it |
| Input over 2,048 tokens | Passages are limited by bytes, never cut inside a syllable, and keep exact offsets |
| Model server down, slow or overloaded | Retry, circuit breaker, then keyword search marked `degraded` |
| Documents added during an outage | Stored and searchable at once; `backfill` adds vectors later |
| Vectors from two models mixed | Refused with a clear message; `reindex` rebuilds |

## Results

**These were measured with multilingual-e5-small, not with Param 2 Embedding**, which is gated and
needs a login. They show that the method works, not how much Param 2 would gain. To measure that, run
[docs/param2_benchmark.ipynb](docs/param2_benchmark.ipynb) on a GPU.

MRR@10 on XQuAD-IN, 400 questions per language, averaged over ten languages not used for tuning:

| Task | Model alone | Keyword alone | RRF | Indic Recall |
|---|---|---|---|---|
| Same language | 0.898 | 0.947 | 0.949 | **0.971** |
| Romanised question | 0.166 | **0.833** | 0.479 | 0.745 |
| Indian-language question, English text | 0.766 | 0.247 | 0.549 | **0.789** |
| English question, Indian-language text | **0.841** | 0.208 | 0.423 | 0.839 |

Method, intervals and limits: [docs/BENCHMARK.md](docs/BENCHMARK.md)

## Start (Windows, VS Code)

Needs Python 3.10 or newer. In the VS Code terminal:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
.\.venv\Scripts\indicrecall serve
```

Open http://127.0.0.1:8080. This runs without any model. To add one, edit `.env`:

| `INDICRECALL_EMBEDDER` | Needs |
|---|---|
| `none` | Nothing. Keyword and sound search only |
| `e5` | `pip install -e ".[e5]"`, then `python scripts/get_e5.py`. Runs on CPU |
| `local` | `pip install -e ".[local]"`, model access, about 8 GB of GPU memory |
| `http` | A `param2-embedding-serve` endpoint in `INDICRECALL_URL` |

After changing it, run `indicrecall doctor`, then `indicrecall reindex`.

## Use

```powershell
.\.venv\Scripts\Activate.ps1        # once per terminal
indicrecall add .\my-documents      # .txt, .md, .jsonl; unchanged files are skipped
indicrecall add .\my-documents --sync   # also remove documents deleted from the folder
indicrecall search "kisan yojana"
indicrecall bench                   # pip install -e ".[bench]"
indicrecall mcp                     # tools for agents: search, get_document
```

HTTP, with full documentation at `/docs`:

```powershell
Invoke-RestMethod http://127.0.0.1:8080/v1/search -Method Post -ContentType "application/json" -Body '{"query":"ration card"}'
```

## Public site

`INDICRECALL_PUBLIC=1` turns on search-only mode: visitors can search but cannot add, delete or
download documents, and each gets a limited number of searches a minute.
[deploy/bharatai](deploy/bharatai/README.md) is a complete example, a scheme finder in five languages.

| Setting | Meaning |
|---|---|
| `INDICRECALL_PUBLIC` | `1` for search-only access without a key |
| `INDICRECALL_RATE` | Searches a minute for each visitor, default 30 |
| `INDICRECALL_PROXIES` | Number of your own reverse proxies in front, default 0 |
| `INDICRECALL_HOSTS` | Host names to answer to |
| `INDICRECALL_ORIGINS` | Other sites whose pages may call the API |
| `INDICRECALL_GROUP_BY` | Metadata field that should appear only once in the results |
| `INDICRECALL_MIN_SIMILARITY` | Hide results below this similarity; depends on the model |
| `INDICRECALL_SITE` | JSON file with the page title, examples and notice |

## Limits

- Vectors are searched exactly, in memory, in one process. 50,000 passages of 512 dimensions took
  about 16 ms a query and 1.3 GB on two CPU cores. Beyond a few hundred thousand, use a vector
  database and keep the fusion.
- Sound matching covers scripts descended from Brahmi. Urdu, Kashmiri, Sindhi in Arabic script,
  Santali (Ol Chiki) and Manipuri (Meetei Mayek) get keyword and model search only.
- PDFs must be converted to text first.
- The fusion weights were chosen with the stand-in model. Check them with `bench` on yours.

## Develop

```powershell
ruff check . ; mypy ; pytest
```

Code is MIT licensed. The benchmark data is CC BY-SA 4.0 and is downloaded, not included.
