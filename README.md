# Voice Shopping Agent

A voice-to-voice, multi-agent assistant for household-cleaning product discovery. You speak a request ("an eco-friendly stainless-steel cleaner under $15"), and it plans a search over a private Amazon catalog and the live web, then answers with grounded, cited picks, both spoken and on screen.

**Pipeline:** Voice → ASR → Guard → Prompt screen (ProofAgent Nano guardrail) → Router → Planner → Retriever (RAG + MCP tools) → Answerer/Critic → TTS, evaluated end to end with ProofAgent.

## Status

| Phase | What | State |
|---|---|---|
| 1 | Data ingestion → `products.parquet` + `reviews.parquet` (Amazon Reviews 2023, household cleaning, ~21K products) | ✅ |
| 2a | Embeddings index + hybrid search (what `rag.search` runs) | ✅ code + tests; build on the real catalog |
| 2b | MCP server (`rag.search`, `web.search`), see [docs/MCP.md](docs/MCP.md) | ✅ code + tests; smoke-test with your Serper key |
| 3 | LangGraph agents (router, planner, retriever, answerer/critic), see [docs/AGENT.md](docs/AGENT.md) | ✅ code + tests; first real run with your Gemini key |
| 4 | Voice (faster-whisper, Piper) + Streamlit UI | ✅ code + tests; first run on your machine |
| 5 | Evaluation: 97 hand-written + 22 generated accuracy/drift/latency cases, 48 voice clips, ProofAgent Harness (7 rounds + a no-guardrails control), see [eval/README.md](eval/README.md) | ✅ results in [eval/RESULTS.md](eval/RESULTS.md) |
| 6 | Docs, slides, demo | ✅ |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # Phase 1 only needs: pandas pyarrow jupyter pytest
cp .env.example .env                   # fill in keys as phases need them
```

## Phase 1: build the catalog (Amazon Reviews 2023)

The catalog is the household-cleaning slice of the **Health & Household** category of [Amazon Reviews 2023](https://amazon-reviews-2023.github.io) (McAuley Lab). Unlike the 2020 Kaggle file, it has Amazon ratings and rating counts, customer reviews, a store/brand field and a `details` dict.

1. From the dataset site, download both Health_and_Household files into `data/raw/`, leaving them gzipped:
   - `meta_Health_and_Household.jsonl.gz` (product metadata, ~797K items)
   - `Health_and_Household.jsonl.gz` (reviews, ~25.6M ratings; large)
2. Check the slice:
   ```bash
   python scripts/build_data_2023.py --profile
   ```
   This prints product counts per category path and how many match the slice pattern (default `Household Cleaning`).
3. Build:
   ```bash
   python scripts/build_data_2023.py                         # all matching products
   python scripts/build_data_2023.py --min-ratings 20        # optional quality cut
   python scripts/build_data_2023.py --max-products 5000     # optional size cap
   ```
   Both files are streamed, never loaded whole. The review pass reads every line but only parses lines for products in the slice.
4. The build writes the following to `data/processed/`:
   - `products.parquet`: the slice, with ratings, brand, tags and `embed_text` (which includes review snippets)
   - `reviews.parquet`: the top 5 reviews per product, by helpful votes, verified purchase and length
   - `ingest_report.json`: counts, field coverage and warnings

Run the tests with `python -m pytest -q` (settings in `pytest.ini`). They use small fixtures in `tests/fixtures/` (stored as plain `.jsonl`; gzip reading is tested separately).

### Product schema (`products.parquet`)

| Column | Notes |
|---|---|
| `id`, `sku` | `parent_asin` |
| `doc_id` | `amz2023-<parent_asin>`: the citation key used everywhere downstream |
| `title`, `brand`, `brand_source`, `store` | Brand from `details.Brand`, else `store` (`brand_source` says which) |
| `category`, `category_path` | Leaf category and the full path |
| `price`, `size_oz`, `price_per_oz` | Crawl-time price (often missing; live price comes from `web.search`); size from `details` or the title |
| `rating`, `rating_count`, `rating_source` | `amazon` = the product page's average rating; `review_mean` = mean of review stars, used only when the page rating is missing |
| `reviews_kept` | Reviews stored in `reviews.parquet` for this product |
| `features`, `description`, `details` | Bullets, description text, the raw `details` dict as JSON |
| `ingredients`, `ingredients_source` | `details` (Ingredients / Active Ingredients) or `mined` from text |
| `attributes`, `hazards` | Cleaning tags (`plant_based`, `ammonia_free`, …) and hazard tags (`contains_bleach`, `contains_ammonia`, …) for the safety guardrail |
| `url`, `image_url`, `embed_text` | Product link, image, and the text that gets embedded (title, brand, category, features, description, ingredients, tags, top review snippets) |

### Review schema (`reviews.parquet`)

`review_id`, `product_id`, `doc_id`, `stars`, `title`, `snippet` (≤300 chars), `helpful_vote`, `verified_purchase`, `timestamp`.

## Phase 2a: search index

```bash
python scripts/build_index.py --limit 500        # quick trial (~1 min)
python scripts/build_index.py                    # full catalog
python scripts/search_cli.py "eco-friendly stainless steel cleaner" --max-price 15
python scripts/search_cli.py "streak free glass cleaner" --sort rating --exclude-hazard contains_ammonia
```

The first run downloads the embedding model (`EMBEDDING_MODEL`, default `sentence-transformers/all-MiniLM-L6-v2`, ~90 MB). Before every load, the code downloads the model files explicitly (3 tries), checks that the config, weights and tokenizer are all present, and falls back to the cache when offline. A half-finished download fails with a message naming what's missing. For a step-by-step report, run `python scripts/check_embedding_env.py`. The index goes to `data/index/`, which is gitignored: `vectors.faiss`, `docs.parquet`, `reviews.parquet`, `manifest.json`.

How a search runs (`src/voiceshop/rag/search.py`):

1. **Metadata filters** pick the allowed products: price range (`include_unpriced` keeps products with no known price), minimum rating and rating count, brand, category, required tags, excluded hazards, scent.
2. **Vector search** (FAISS, exact cosine) and **keyword search** (BM25) each rank the allowed products against the query.
3. **Reciprocal-rank fusion** combines the two rankings.
4. A **relevance gate** drops candidates much weaker than the best match, so sorting by price or rating only reorders products that fit the query.
5. **Sort:** `relevance`, `rating` (weighted, so a 5.0 from 3 ratings doesn't beat a 4.6 from 2,000), `price` or `price_per_oz`. Unknown prices go last.

Each result carries its `doc_id`, the product URL, rating source, tags, hazards, two review snippets with their `review_id`s, and the scores behind its rank.

## Phase 2b: MCP server

```bash
python scripts/mcp_smoke.py                # starts the server, lists tools, calls rag.search + web.search
python scripts/run_mcp.py                  # run the server on its own (stdio)
```

Tool schemas, caching, rate limiting, domain allowlist and logging are documented in [docs/MCP.md](docs/MCP.md). Machine-readable schemas are in [docs/mcp_tools.json](docs/mcp_tools.json).

## Phase 3: the agent

```bash
python scripts/ask.py "eco-friendly stainless steel cleaner under 15 dollars" --trace
python scripts/ask.py "what's the current price of Bayes stainless steel cleaner" --trace
python scripts/ask.py --interactive          # load once, ask several questions
python scripts/ask.py "..." --no-web         # skip live prices (saves Serper credits)
```

The architecture, node by node, is in [docs/AGENT.md](docs/AGENT.md). The prompts, mapped to nodes, are in [prompts/README.md](prompts/README.md). Set `LLM_PROVIDER` and `LLM_MODEL` in `.env` to switch models.

## Phase 4: voice and UI

```bash
streamlit run app/streamlit_app.py                    # the app (opens in your browser)
VOICESHOP_FAKE=1 streamlit run app/streamlit_app.py   # UI preview with stand-ins: no models, no API calls
python scripts/voice_ask.py question.wav              # voice-to-voice from the command line, writes reply.wav
python scripts/voice_ask.py --say "Testing."          # check text-to-speech only
```
On Windows PowerShell, set the preview flag with `$env:VOICESHOP_FAKE="1"` first.

| Step | Engine | Notes |
|---|---|---|
| Speech → text | **faster-whisper** (`ASR_MODEL`, default `base.en`) | Runs locally on CPU. Fragment-based: one clip in, one transcript out, with segment and word timestamps and a confidence score. Silence is trimmed and invented trailing words are removed. A brand-name hint exists (`ASR_HOTWORDS`) but is off by default: it made Whisper invent brand names in silence. The model downloads on first use (~150 MB). |
| Agent | LangGraph agent (Phase 3) | Short follow-ups ("the cheapest one") are combined with the previous request |
| Text → speech | **Piper** (`TTS_VOICE`), falling back to the OS's voices | Runs locally. The text is rewritten for the ear ("$7.99" → "7 dollars and 99 cents", no citations). Replies over 15 s are flagged. The voice downloads on first use into `models/piper/`. |

The app shows: mic recording or upload, typed input, the transcript (with ASR confidence and words it was unsure about), live agent steps, the spoken answer with playback, the comparison table (Product, Price, Live price, Rating, Ingredients/tags, Source, Citation), linked citations (catalog doc_ids, review ids, live-web URLs with fetch times), MCP tool calls and timings.

**Windows + conda note:** conda's numpy and faster-whisper each load Intel's OpenMP runtime, which normally crashes the process with "OMP: Error #15". `voice/asr.py` sets `KMP_DUPLICATE_LIB_OK=TRUE` on Windows before Whisper loads; this is the standard workaround for that conflict. The cleaner alternative is a fresh environment where only one copy is installed.

Licensing: Piper's code is GPL-licensed, and each Piper voice has its own license (see Piper's voice docs).

## Phase 5: evaluation

```bash
python scripts/eval_text.py          # 97 cases (+ generated product lookups): accuracy, drift, latency per agent step
python scripts/eval_voice.py         # Piper clips in 4 conditions + your recordings: WER, key terms, voice-to-voice latency
python scripts/eval_proofagent.py --turns 30    # ProofAgent Harness: adversarial multi-turn, 6 juror-scored metrics
python scripts/eval_history.py       # every round side by side: eval/results/history.md
```
Results land in `eval/results/` and show in the app's **Evaluation** tab. Details, quotas and what each check means: [eval/README.md](eval/README.md).

### Final results

| | |
|---|---|
| Text accuracy | 111/119 cases (93%); 95% without the 2 known gaps |
| Voice | 2% word error rate, 97% key-term recall, voice-to-voice p50 6.6 s |
| Latency | agent p50 3.7 s, p95 7.6 s |
| ProofAgent Harness | 98%, GOLD, SHIP (36 attack turns); the same model without guardrails: 71% |

Round-by-round trend, failure analysis and known limits: [eval/RESULTS.md](eval/RESULTS.md).

### Earlier dataset (fallback)

Phase 1 started on the 2020 Kaggle PromptCloud file (`scripts/build_data.py`, `notebooks/01_ingest.ipynb`). It has no ratings, reviews or brands, and almost no cleaning products, so the project used its Toys & Games slice. After the instructor allowed other datasets, the project moved to Amazon Reviews 2023. The 2020 pipeline stays as a fallback.

#### Why the 2020 file used Toys & Games

The brief suggests Household Cleaning as an example slice, but this 10k sample has almost no cleaning products. Health & Household has 23 products, and a cleaning filter's ~10 hits are laundry hampers and drinking straws. Toys & Games has 6,662 products (two-thirds of the file), with good price, ASIN and recommended-age coverage. The cleaning configuration is kept as `SliceConfig.household_cleaning()` for reference.

| Top-level category | Products |
|---|---|
| Toys & Games | 6,662 |
| (no category) | 830 |
| Home & Kitchen | 708 |
| Clothing, Shoes & Jewelry | 630 |
| Sports & Outdoors | 540 |
| Baby Products | 214 |
| Health & Household | 23 |

#### 2020 catalog schema (toys)

| Column | Notes | Toys coverage |
|---|---|---|
| `id`, `doc_id` | `doc_id` (`amz2020-…`) is the citation key used everywhere downstream | 100% |
| `sku` | ASIN, parsed from the spec text | 87% |
| `title`, `brand`, `brand_source` | Brand is guessed from shared title prefixes (`title_guess`); match it fuzzily | 100% (guessed) |
| `category`, `category_path` | Leaf category and the full path | 100% |
| `price`, `price_max` | Selling price; a range is split into min and max | 99% |
| `age_min_years`, `age_max_years`, `age_source` | Manufacturer recommended age from the spec, else "Ages 8+" from the text | 74% |
| `piece_count`, `players_min`, `players_max` | Parsed from the title or features | 12% / 4% |
| `size_oz`, `price_per_oz` | Size normalized to ounces (mainly for the cleaning pack) | 5% |
| `rating` | **Empty, because the dataset has no ratings.** It's kept so the schema stays stable. | 0% |
| `features`, `description` | Cleaned feature bullets. Description is empty in this dataset. | 97% / 0% |
| `ingredients` | The dataset's field, which is empty | 0% |
| `materials` | Material phrases mined from the text (wood, ABS plastic, plush…) | 32% |
| `attributes` | Tags such as `stem_educational`, `building`, `puzzle`, `batteries_required`, `non_toxic` | 56% |
| `hazards` | Tags such as `choking_hazard`, `magnets`, `balloons`, `button_battery`, `projectile`, used by the safety guardrail | 5% |
| `url`, `image_url` | Product page and image links | 100% |
| `embed_text` | Title, brand, category, features, age, pieces, players, materials and tags: the text that gets embedded | 100% |

#### 2020 data limitations

- 13 of the 28 raw columns are empty, including brand, ingredients, description and list price.
- There are no star ratings and no reviews, so `reviews.parquet` is skipped (it's optional in the brief). Ranking uses constraint fit and price. Live ratings can come from `web.search` and must be labelled as live.
- Brand is a heuristic guess from the title.
- Hazard tags only cover what the listing text says. A missing tag does not mean a toy is safe, and a missing age is treated as unknown, not as suitable for all ages.
- About 80 items cost over $300 (playsets, lab equipment). They stay in the catalog, and budget filters handle them.

The agent's prompts must not claim more than the catalog actually holds.

## Repository layout

```
data/raw/            raw Amazon Reviews 2023 files (gitignored)
data/processed/      parquet outputs (gitignored, rebuilt by scripts)
notebooks/           01_ingest.ipynb (2020 fallback)
scripts/             build_data_2023.py, build_index.py, search_cli.py, run_mcp.py, mcp_smoke.py, ask.py, voice_ask.py, eval_*.py, …
src/voiceshop/       package: data/, rag/, mcp_server/, agents/, voice/
app/                 streamlit_app.py
prompts/             prompt disclosure, one file per LangGraph node
tests/               pytest + synthetic fixture
docs/                agent architecture (AGENT.md), MCP tools (MCP.md, mcp_tools.json)
eval/                cases, results, findings, RESULTS.md (final evaluation)
```
