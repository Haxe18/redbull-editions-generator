# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Red Bull Editions data collection and processing system that fetches product information from Red Bull's public APIs and normalizes it using Google Gemini AI. The system collects data from 68+ unique countries (with multi-language support) and produces standardized JSON output.

## Architecture

The project follows a pipeline architecture:
1. **collector.py** - Production-ready collector (Pylint 9.92/10) with multi-language support
   - **Clean Architecture**: Dataclasses, NamedTuples, separation of concerns
   - **HTTP Optimization**: Connection pooling with retry strategy (exponential backoff)
   - **Multi-Language**: Merges editions from multiple language versions per country
   - **Language Priority**: English > German/Dutch > Others (shared logic in `lib/locale_priority.py`, used by both collector and processor)
   - **Empty Countries**: Countries yielding no editions are excluded from the summary (listed in metadata as `countries_without_editions`, not counted as successful)
   - **Error Handling**: Custom exception hierarchy (CollectorError, APIError, DataProcessingError)
   - **Configuration**: Externalized frozen dataclass for all constants
2. **processor.py** - Processes raw data with AI normalization
   - **Independent Operation**: Works directly with raw files
   - **Single Country Updates**: Directly updates final JSON by default
   - **Alphabetical Sorting**: Countries and editions sorted alphabetically by name for stable diffs
   - **Optimized AI Prompts**: Reduced from ~300 to ~100 lines for faster processing
   - **Intelligent Flavor Matching**: Maps variations like "Grapefruit-Woodruff" → "Woodruff & Pink Grapefruit"
3. **GitHub Actions** - Automates daily collection and processing

## Commands

### Setup
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install .

# Set up environment
cp .env.example .env
# Add GEMINI_API_KEY to .env file
```

### Data Collection
```bash
# Test mode (3 countries)
python collector.py --test

# Small batch (10 countries)  
python collector.py --small

# All countries
python collector.py

# Specific number of countries
python collector.py 5

# Development mode (no rate limiting)
python collector.py --no-rate-limit

# Specific country with custom URL (requires --country option)
python collector.py --country Netherlands --custom-url "https://web.archive.org/web/20240827090215/https://www.redbull.com/v3/api/custom/header/v2?locale=nl-nl"
# Note: --custom-url only works with --country option, will error if used alone
```

### Data Processing
```bash
# Basic processing
python processor.py

# Force reprocess all: invalidates per-country cache hashes upfront, bypasses global UUID
# cache and per-edition cache so every edition goes through Gemini again.
# Regression-safe: a previously APPROVED flavor whose raw input is unchanged is anchored
# (never overwritten by non-deterministic AI drift) — see _anchor_approved_flavors.
# Gemini runs at temperature=0 for reproducible output.
# Resumable on abort: re-running without --force continues from where it left off —
# completed countries have fresh hashes (cache hit), unprocessed ones still miss.
python processor.py --force

# Verbose mode with detailed console output
python processor.py --verbose

# Debug mode with API logging to files
python processor.py --debug

# Process single country (updates final JSON)
python processor.py --country Germany

# Process single country to separate file (legacy behavior)
python processor.py --country Germany --separate-file

# Combine options
python processor.py --force --verbose --country Spain
```

### Testing & Quality
```bash
# Python linting
pylint collector.py      # Score: 9.92/10
pylint processor.py      # Check processor score
flake8 collector.py      # PEP 8 compliance

# Type checking
mypy collector.py --strict

# Syntax validation
python -m py_compile collector.py processor.py
```

## Key Features

### Production-Ready Code (collector.py refactored 2025)
- **Pylint Score**: 9.92/10 (exceptional code quality)
- **Architecture Improvements**:
  - Config externalized as frozen dataclass
  - EditionProcessingContext NamedTuple for cleaner method signatures
  - Helper methods extracted to reduce complexity (max 15 lines per method)
- **HTTP Session Management**:
  - Connection pooling with HTTPAdapter
  - Automatic retry with exponential backoff (3 retries per HTTP request)
  - Configurable retry parameters (502, 503, 504 status codes)
- **Country-Level Retry Logic** (NEW):
  - **Automatic Retry**: 1 retry per country (2 attempts total)
  - **Retry Delay**: 5 seconds between country-level retries
  - **Fail-Fast**: Stops immediately on final failure with Exit Code 1
  - **No Partial Results**: Aborts collection entirely if any country fails after retries
  - **Detailed Error Messages**: Shows exact failure reason in console output
- **Error Handling**:
  - Custom exception hierarchy (CollectorError, APIError, DataProcessingError)
  - Multi-level retry strategy (HTTP + Country level)
  - Fail-fast behavior for production/CI pipelines
  - Structured error reporting with Exit Code 1
- **Logging**:
  - Consistent use of logger throughout (no print statements)
  - Appropriate log levels (DEBUG, INFO, WARNING, ERROR)
  - Structured log messages with context
  - Retry progress indicators (🔄) in console output

### Multi-Language Collection (collector.py)
- Merges editions from multiple language versions per country
- Language prioritization: English > German/Dutch > Others
- Intelligent deduplication by product characteristics
- Conservative rate limiting (1.0-2.5s random delay)
- Chrome User-Agent for better compatibility
- **Custom URL Support**: Archive.org snapshots (requires --country option)
- **Automatic Proxy URL Cleaning**: Removes proxy prefixes by detecting second http(s)
- **Improved Methods**:
  - `_retry_request()`: Generic retry logic for all HTTP requests
  - `_process_single_country()`: Extracted from collect_all_data
  - `_initialize_collection_metadata()`: Cleaner initialization
  - `_collect_domain_editions()`: Modular domain processing

### Parallel Processing (processor.py)
- **Independent Processing**: Discovers countries directly from raw files, no collection_summary.json dependency
- **Direct Updates**: Single country processing updates final JSON by default
- **Enhanced Per-Edition Cache Intelligence**: Smart cache reuse for mixed scenarios (cached + new editions)
- **Robust Error Handling**: Automatic validation and retry mechanism for incomplete normalization (up to 2 attempts)
- **Translation Priority System**: Flavor field is SOURCE OF TRUTH, prioritized over description text
- **Intelligent Changelog Creation**: Only creates changelog files when edition data actually changed (not on reruns with identical output)
- **Legacy Mode**: `--separate-file` flag for backward compatibility (separate output files)
- Processes 3 countries simultaneously using ThreadPoolExecutor
- Manual corrections system via `data/corrections.json`
- Smart caching to minimize Gemini API calls with edition-level granularity
- Enhanced debug mode with detailed cache statistics ("X cached, Y need translation")
- Force reprocess option properly respected for single country processing

### Edition Retention (collector.py)
Protection lives in `_save_country_data()` — before writing the raw file, compare old vs new editions. Both protections keep raw data complete so the full pipeline (Gemini, processor, final JSON) sees all editions naturally.

- **Hard Protection — Energy Drink**: The base "Energy Drink" edition is unconditionally re-injected from the previous raw file if the API drops it
  - Logged with `🛡️` prefix: `Protected: 'Energy Drink' disappeared from API for X — retaining from previous raw data`
  - Triggered for Azerbaijan in 2026-03 when the API silently stopped returning the base product

- **URL Verification — Other Editions**: Editions that vanish from the API are verified via HTTP HEAD request
  - If the product URL returns HTTP 200, the edition is retained from the previous raw file
  - Redirects (`_verify_edition_url`): a single redirect to a URL with the **same last path segment** that returns
    HTTP 200 counts as live (moved page, e.g. `/energydrink/red-bull-ruby-edition` → `/energydrink/products/red-bull-ruby-edition`).
    Any other redirect counts as offline — Red Bull sends retired products to the overview page `…/red-bull-editions-energy-drinks`
  - Triggered for the UK Ruby Edition in 2026-09: the API dropped it, the old URL answered 301, and treating every 3xx as offline lost it
  - Logged: `Edition 'X' disappeared from API for Y but URL still live — retaining`
  - Uses `self.session` (existing connection pool + retry strategy), 0.5s delay between checks
  - Skip with `--skip-url-verify` flag (faster, but may lose temporarily missing editions)

- **Incomplete Editions — GraphQL HTTP 400**: an edition whose GraphQL request answers HTTP 400 with
  `missing one or more of fields` in the body is skipped
  (warning `⏭️ Skipping 'X' for Y: GraphQL rejected the edition (HTTP 400)`), not treated as a country failure.
  Red Bull lists new editions in the header API before their CMS entry is finished; GraphQL then answers
  `missing one or more of fields 'brandingHexColorCode', 'flavour', …` (Poland Coconut Edition, 2026-12).
  The edition appears on the first run after the entry is complete. A known edition that starts answering 400
  falls under URL Verification above. Implemented via `IncompleteResourceError` and
  `_retry_request(raise_on_bad_request=True)`; every other GraphQL failure (any other 400, 5xx, timeout) still fails the country

- **Why collector and not processor**: The processor has no raw data (UUID, image URL `{op}` template, GraphQL data) to re-inject a missing edition — it can only work with what the raw file contains

### Error Handling & Recovery (processor.py)
- **API Key Expiration Detection**:
  - Detects "expired" in Gemini API error messages
  - Immediately sets abort flag to stop all parallel processing
  - Cancels all pending futures in ThreadPoolExecutor
  - Exits with code 1 without saving any data
  - Clear error message: "Please renew your Gemini API key in .env file"
- **Corrections.json Validation**:
  - Validates JSON syntax on load
  - Hard stop with sys.exit(1) on invalid JSON
  - Shows exact line/column of syntax error
  - Prevents processing with corrupted corrections
- **Abort Flag Mechanism**:
  - Thread-safe `_abort_flag` for critical errors
  - Checked before starting new country processing
  - Prevents data corruption when errors occur
  - Clean shutdown of all parallel tasks

### Data Normalization Rules
- **Pre-processing** (before AI translation):
  - All "Açai" variations (açaí, açaï, açaì, etc.) → "Acai" in raw data
  - Applied to `_raw_flavor` and `_standfirst` fields
  - Ensures consistent handling regardless of source language
- **Names**:
  - "Sugarfree" → "Energy Drink Sugarfree"
  - "Zero" → "Energy Drink Zero"
  - **"Xero"** (South Africa branding for Red Bull Zero) → "Energy Drink Zero" (flavor "Zero Sugar", `sugarfree: true`). Recognized as a Zero variant in `_get_energy_drink_variant`; `enforce_sugarfree_logic` also lists "xero" as a sugarfree keyword as a safety net.
  - **NEVER**: "The Original Edition" (must be "Energy Drink")
  - **NEVER**: "The Zero Edition" (must be "Energy Drink Zero")
  - **AI Name Validation** (prevents hallucinations like Apple→Apricot):
    - After AI translation, the name is validated against the raw source title (`header_data.content.title`) and the `product_url`
    - If either matches an APPROVED_EDITION, that match acts as ground truth
    - A trailing "Sugarfree" is stripped before the lookup and re-added to the expected name
      (`_strip_sugarfree_suffix`) — the list holds only core names, so "Cherry Edition Sugarfree" used to find nothing
    - A raw title that is itself a base variant (`_get_energy_drink_variant`, e.g. South Africa's "Xero") is ground truth too
    - An edition missing from APPROVED_EDITIONS gets no ground truth, and the prompt pushes the AI onto the
      nearest listed name (Cherry → Ruby, Cherry/Açaí → Berry in 2026-10). **Add a new edition name to the list.**
    - If AI-generated name differs from ground truth → Warning logged, correct name used
    - Log pattern: `⚠️ Edition name mismatch: AI said 'X' but source data indicates 'Y' → using 'Z'`
- **Editions**: Prefixed with "The" (e.g., "The Summer Edition")
  - Exception: Basic Energy Drink variants don't get "The" prefix
- **Flavors**:
  - **Translation Priority**: ALWAYS prioritize direct translation of 'flavor' field over description text
  - Combined flavors use hyphens (e.g., "Coconut-Blueberry")
  - "Sugarfree" kept standalone, removed from combinations
  - **Intelligent variation matching**: "Grapefruit-Woodruff" → "Woodruff & Pink Grapefruit"
  - **Specific translations**:
    - "Waldbeere/Waldbeeren" → "Forest Berry" (NOT "Raspberry")
    - **Forest Berry vs Forest Fruits** (DISTINCT flavors):
      - German "Waldbeere/Waldbeeren" → "Forest Berry"
      - English "Forest fruit/fruits" → "Forest Fruits"
      - These are different flavors and must NOT be interchanged
    - **Apricot Edition**: "Apricot-Strawberry" is the standardized order (NOT "Strawberry-Apricot")
      - Enforced via global corrections in corrections.json
      - Applies to Apricot/Amber/Summer Edition variants
  - Exceptions: "Pear Cinnamon" (space), "Grapefruit & Blossom" (keeps &)
- **Alphabetical Order**: Countries sorted alphabetically; editions within each country sorted by name
- **URLs**: All HTTP converted to HTTPS
- **Text**: Always in English (translated if necessary)
- **Brand**: "Red Bull" removed from names (case-insensitive)
- **JSON**: 4-space indentation

### Enhanced Translation Rules (2025 Update)
- **Strict 1:1 Translation**: AI instructed to translate EXACTLY as written, no interpretation
- **Specific Mappings**: 
  - Maracujá → Maracuja (NOT Passion Fruit)
  - Curuba → Curuba (NOT cuban)
- **Guarded Validation**: Step 3 may only replace a flavor when the current value is NOT approved
  AND the proposed value IS approved (`_should_apply_validation_flavor_correction`) — it can never
  overwrite an already-correct flavor (prevents e.g. "Citrus Zest" → "Pomelo")
- **Regression Anchor**: `_anchor_approved_flavors` restores a previously approved flavor when the
  raw input is unchanged, protecting curated values from non-deterministic AI drift on `--force`
- **Step 2 normalize** returns the translated flavor AS-IS (no approved-list matching in the prompt);
  flavor normalization is handled by post-processing (`clean_flavor_name`)
- **Flavor rules live in `data/flavors.json`**, not in the code (see *Flavor Rules File* below)
- **Flavor Alias Map** (`aliases`): the approved list is only an allow-list — it cannot pull a
  locale variant onto the canonical name. Variants arise because every locale words the same product
  differently ("fruits des bois", "gozdni sadeži", "berries") and the AI translates 1:1 as instructed.
  Fuzzy matching in `clean_flavor_name` cannot bridge them (e.g. "Pistachio-Forest Fruits" scores 0.65
  against "Pistachio-Berries", below `SIMILARITY_THRESHOLD` 0.75), so Step 3 was the only safety net —
  and that is a non-deterministic AI step. Explicit aliases make the mapping deterministic.
  Alias keys ignore case, hyphens, ampersands, whitespace **and a spelled-out "and"**, so one entry
  covers "Pistachio & Forest Fruits", "Pistachio-Forest Fruits" and "Pistachio and Forest Fruits".
  The map is consulted twice: before all other matching, and again at the very end — normalization
  itself turns a loose spelling into the canonical hyphenated form, which may be an alias key.
  The "and"-insensitivity applies to the alias and word-order keys only. The `SequenceMatcher`
  similarity pass deliberately keeps "and" (`_get_similarity_key`): dropping it shortens a
  two-ingredient input and inflates its ratio against a one-ingredient approved flavor
  ("Watermelon and Mint" would score 0.83 against "Watermelon" and silently lose the Mint).
  **When a new edition name is standardized, add the locale variants to `aliases` — not only to
  `approved_flavors`.**

### Region Emoji System
- **Unique emojis** for regions with "INT" flag code
- **Cached in** `data/region_emojis.json`
- **Priority order**:
  1. Flag mappings (e.g., Europe → 🇪🇺)
  2. Characteristic mappings (e.g., Caribbean → 🌴, Middle East → 🐪)
  3. Dynamic mappings (generated by Gemini for new regions)
  4. Fallback → 📍
- **No duplicates**: Each emoji is unique across all countries/regions
- **Gemini integration**: Automatically generates emojis for new regions

## Data Flow

1. **Input**: Red Bull API endpoints
   - Header API: `https://www.redbull.com/v3/api/custom/header/v2`
   - GraphQL API: `https://www.redbull.com/v3/api/graphql/v1/`

2. **Storage Structure**:
   - `data/raw/` - Raw API responses per country
   - `data/processed/` - Normalized data after Gemini processing
   - `data/corrections.json` - Manual corrections configuration
   - `data/flavors.json` - Approved flavor list and alias map (source of truth)
   - `data/redbull_editions_final.json` - Final consolidated output
   - `data/collection_summary.json` - Statistics and metadata

3. **Output Format**: 
```json
{
  "Country": {
    "flag": "🇦🇱",
    "editions": [
      {
        "name": "Energy Drink",
        "flavor": "Energy Drink",
        "flavor_description": "...",
        "sugarfree": false,
        "color": "#2F4581",
        "image_url": "...",
        "alt_text": "...",
        "product_url": "https://..."
      }
    ],
    "flag_url": "..."
  }
}
```

## Manual Corrections System

Create/edit `data/corrections.json`:
```json
{
  "corrections": [
    {
      "id": "graphql-id:locale",
      "field": "flavor",
      "search": "Original Text",
      "replace": "Corrected Text"
    },
    {
      "id": "f900c5b7-d33e-4a8e-a186-5cee5bd291a1",
      "field": "flavor",
      "search": "Strawberry-Apricot",
      "replace": "Apricot-Strawberry"
    },
    {
      "id": "22f260ac-2e6a-4082-9469-3bba2de2b523:en-ZA",
      "field": "flavor_description",
      "match_mode": "partial",
      "search": "Sea Blue Edition",
      "replace": "Blue Edition"
    }
  ]
}
```

**ID Format (Flexible Matching)**:
- **Country-Specific**: `"id": "UUID:de-DE"` → Applies only to Germany
- **Global (Multi-Country)**: `"id": "UUID"` → Applies to ALL countries with this UUID
- Example: `"id": "c55e5804-ce3c-4289-8d89-930b6d678501"` applies to FI, DE, GB, etc.
- **Real-world example**: The Apricot Edition correction above applies globally to ~16 countries

**Match Modes**:
- **`"exact"` (default)**: Entire field value must match `search` (case-insensitive). Prevents accidental partial matches (e.g. `"Peach"` won't match `"White Peach"`). Omit `match_mode` to use this default.
- **`"partial"`**: `search` is replaced as a substring anywhere in the field value (case-insensitive check, case-sensitive replace). Useful for long text fields like `flavor_description` where the full value may change upstream. A failed partial match is logged to the changelog.

**Field Mapping (Automatic)**:
- Use `"flavor"` in corrections → internally maps to `"_raw_flavor"`
- Use `"flavor_description"` → internally maps to `"_standfirst"`
- This allows intuitive field names while the processor handles the technical details
- **`"image_url"` and `"alt_text"`** are also correctable: they target the final output fields directly (no raw-field mapping). Both are re-extracted from raw data every run (never cached), so corrections apply reliably even on cache hits. Use `match_mode: "partial"` for `image_url` since the value contains the image transformation prefix.

**Prefer a global correction over duplicated locale-specific ones**: if the same `search` → `replace`
is needed for several locales of one UUID, use a single global entry. It covers locales that do not
carry the edition yet, so a returning seasonal edition is corrected without a new entry.

**Active Global Corrections**:
- **Apricot/Amber/Summer Edition** (`f900c5b7-d33e-4a8e-a186-5cee5bd291a1`): enforces
  "Apricot-Strawberry" order. Brazil overrides it locale-specifically with "Strawberry & Peach".
- **Peach Edition** (`c55e5804-ce3c-4289-8d89-930b6d678501`): `Peach` → `White Peach`.
  Serbia overrides locale-specifically (`Breskva`).
- **Lilac Edition Sugarfree** (`eb9c22db-6c3d-4a68-b4e3-c915c59b1414`):
  `Wildflower-and-Pink Grapefruit` → `Woodruff & Pink Grapefruit`. Turkey overrides (`Pomelo`).
- Plus `41e97cb8` (Iced Gummy Bear → Iced Vanilla Berry), `1ad9d76b` (Coconut → Coconut-Blueberry),
  `2b3e7c7e` (Juneberry → Cherry & Wild Berries), `9484225a` (Gletschereis → Glacier Ice).

**Restore Protection**: when an edition has both a global and a locale-specific correction for the
same UUID + field, the locale-specific one wins and the global is skipped **for that edition only**.
The check is scoped to `UUID:locale`, not to the bare UUID — `corrections_tracking` lives for the
whole run, so a UUID-wide check let one country's locale correction suppress the global correction
for every country processed afterwards (order-dependent, and flaky with parallel workers).

**Auditing corrections**: a correction that no longer matches anything is dead weight. Check with
`_raw_flavor` / `_standfirst` from `data/raw/`, remembering that `apply_corrections` normalizes Açai
variants (`Açai` → `Acai`) *before* matching — raw data alone gives false negatives.

## Flavor Rules File

`data/flavors.json` is the source of truth for flavor normalization. `processor.py` holds no flavor
list of its own — it loads this file at startup into `self.approved_flavors` / `self.flavor_aliases`.

```json
{
    "approved_flavors": ["Apricot-Strawberry", "Pistachio-Berries", "..."],
    "aliases": {
        "Pistachio-Forest Fruits": "Pistachio-Berries",
        "Pistachio-Forest Berry": "Pistachio-Berries",
        "Curuba": "Curuba-Elderflower"
    }
}
```

- **`approved_flavors`**: allow-list. A flavor matching an entry (exact, fuzzy, word-order, or
  similarity ≥ `SIMILARITY_THRESHOLD`) is kept or normalized to that spelling.
- **`aliases`**: explicit variant → canonical mapping, applied before all other matching.
- **`_comment`**: free-text array, ignored by the loader.

**Cache coupling**: the SHA256 of the file is stored per country as `_flavors_hash`, and a new rule
takes effect on the next run **without `--force`** — the same guarantee `corrections.json` has.

The hash alone does not deliver that. It only decides whether a country takes the whole-country
short-circuit; underneath it, the per-edition cache still holds the flavor spelling from when the
entry was written. So `clean_flavor_name` is re-run on cached values in **both** cache paths, exactly
as corrections are: in the short-circuit loop for fully cached countries, and in
`_populate_edition_from_cache` for reprocessed countries whose editions are fingerprint-stable.

Corrections run **first** and normalization skips any field they just set (`_corrected_fields`),
matching the guard the fresh path already uses. The order matters: `apply_corrections` is an exact
search/replace, and cached entries carry no `_raw_flavor`, so normalizing first would rewrite the
very value a correction looks for and disable it permanently.

Note the limit: the guard only fires on the run where the correction actually matches. Afterwards the
cached value *is* the `replace` value, `search` no longer matches, and normalization runs over it
unguarded. Harmless while every correction's `replace` value is `clean_flavor_name`-stable (all of
them are today), but a correction whose target is a non-approved value within similarity range of an
approved one would be silently undone. Check that when adding one.

This costs no API calls — it is local computation on values already in the cache. Note that
`global_uuid_cache.json` keeps its stored spelling: entries are normalized when read, not healed at
rest.

**Fail-fast validation** (all exit code 1): file missing, invalid JSON, empty `approved_flavors`, an
alias pointing at a target that is not in `approved_flavors`, two aliases that normalize to the same
lookup key, or an alias key equal to the key of a *different* approved flavor (the alias pass runs
before the approved-list check, so it would silently rewrite that flavor). An alias whose key matches
its own target is allowed — it resolves to the identical value.

**Why this matters**: on 2025-09-15 a new canonical name was added to the approved list only. That is
an allow-list entry, not a rule — France and Slovenia kept producing their own literal translations for
days, and the eventual "fix" was a lucky roll of the non-deterministic Step 3 validation.

## Intelligent Caching System

### Per-Edition Cache Logic
The processor uses intelligent caching to minimize Gemini API calls:

1. **Hash-Based Change Detection**: Uses SHA256 hash of raw edition data to detect changes
2. **Edition-Level Granularity**: When data changes, only new/modified editions are processed
3. **Cache Reuse**: Existing editions with unchanged data reuse cached translations
4. **Automatic Cache Invalidation**: Stale cache entries are automatically identified and updated

### Cache Behavior Examples
- **New Edition Added**: Only the new edition is translated, existing 7 editions use cache
- **Edition Removed**: Cache automatically adapts, no API calls needed
- **Edition Modified**: Only the modified edition is re-translated
- **Mixed Scenario**: Intelligently handles partial cache hits with new editions
- **No Changes**: Complete cache hit, no API calls

### Enhanced Verbose Output
Use `--verbose` flag to see detailed cache statistics and validation:
```
📊 Cache stats: 7 cached, 1 need translation
♻️ Using cached translation for Energy Drink
🆕 New edition needs translation: Winter Edition
⚠️ Normalization count mismatch: Expected 8, got 7
🔄 Retrying normalization for missing editions (attempt 1/2)
✅ Successfully normalized missing editions. Total: 8
```

### Error Recovery System
The processor includes robust validation and recovery:
- **Automatic Validation**: Ensures all input editions receive normalization
- **Retry Mechanism**: Up to 2 automatic retries for missing normalized data
- **Graceful Degradation**: Continues with partial results if retries fail
- **Detailed Logging**: Shows specific edition names and IDs for missing data

This approach reduces API costs by ~90% for incremental changes while ensuring data accuracy.

### Global UUID Cache
`data/processed/global_uuid_cache.json` is read **before** the per-country cache. `--country` runs must
load and save it as `process_all()` does (done in `main()`): until 2026-10 they did not, so a
`--force --country` fix landed only in the per-country file and the next full run restored the stale
global entry (the UK Cherry → Ruby name came back that way).

### Intelligent Changelog System

The processor only creates changelog files when the output data actually changed.

**Changelog is created when:**
- Edition data differs from previous run (`editions_added`, `editions_updated`, or `editions_removed` non-empty)
- Processing errors occurred
- Daily API limit was hit (incomplete run)

**Changelog is skipped when:**
- All countries used cached data (no data diff)
- Countries were reprocessed but produced byte-identical output (e.g. reformatted `corrections.json` invalidated cache but data unchanged)
- Only correction/ID-mapping warnings occurred — those are printed to the console instead

**Output messages:**
```
💾 Final data saved to: data/redbull_editions_final.json    # Data changed
💾 Final data unchanged: data/redbull_editions_final.json   # No diff

📝 Changelog saved to: data/changelogs/changelog_20250909_143022.md  # Changes made
📝 No changes made - changelog skipped                                # No diff
```

**Warning surfacing:**
- `corrections_failed` and `id_mappings_failed` are printed to the console during the run regardless of whether a changelog is written
- A **global** correction is never reported as failed per edition: it targets every edition sharing the
  UUID, so most will not match its `search` text by design. It surfaces under *Unused Corrections*
  only when it matched nothing in the entire run
- If a changelog IS written, they also appear there
- If no changelog is written, the end-of-run summary lists each failure explicitly

### Validation System

The processor includes active Step 3 validation that:
- **Checks all flavors** against APPROVED_FLAVORS list  
- **Automatically corrects** non-approved flavors
- **Prevents translation errors** (e.g., "Passion Fruit" → "Maracuja", "cuban" → "Curuba")
- **Shows corrections** in debug mode with 🔧 icons
- **Respects manual corrections** from corrections.json file

## API Configuration

### Rate Limiting & Retry Configuration
- **HTTP-Level Retries**: 3 automatic retries per request (502, 503, 504 errors)
- **Country-Level Retries**: 1 retry per country (2 total attempts)
  - Configurable via `Config.COUNTRY_MAX_RETRIES` (default: 1)
  - Delay via `Config.COUNTRY_RETRY_DELAY` (default: 5 seconds)
- **GraphQL Delay**: Random 1.0-2.5 seconds between GraphQL requests (conservative 2x)
- **Domain Delay**: 500ms between country fetches
- **Processor Delay**: 7 seconds minimum between Gemini API calls
- **Development Mode**: Disable with `--no-rate-limit` flag

### Collection Date Optimization (2025-10-22)
- **Smart Date Preservation**: `collection_date` only updated when changes detected
- **Prevents Unnecessary Commits**: Avoids git commits when no data changes
- **Implementation**: Reads previous `collection_date` from `collection_summary.json`
  - If `changes_detected` is empty → preserves old date
  - If `changes_detected` has countries → sets new date
- **Benefit**: Cleaner git history with commits only when data actually changes

### Collector Retry Behavior
When a country fails (e.g., API timeout, HTTP error):
1. **First Attempt Fails** → Wait 5 seconds
2. **Second Attempt** (Retry) → Try again
   - **Success** ✅ → Continue with next country
   - **Failure** ❌ → **Stop immediately with Exit Code 1**

**Example Output**:
```
[53/67] Processing Romania...
  ❌ ro-ro: Header API failed (HTTP 502 Bad Gateway)
  🔄 Retrying Romania in 5 seconds (attempt 2/2)...

[Retry] Processing Romania...
  ❌ ro-ro: Header API failed (HTTP 502 Bad Gateway)

❌ COLLECTION FAILED
Error: Romania failed after 2 attempts: API error for Romania
Collection aborted - no partial data saved
```
**Exit Code**: 1 (CI/CD pipeline will fail)

### Gemini AI Integration
- Model: `gemini-3.1-flash-lite-preview`
- Used for text normalization and translation
- Fallback processing when API key unavailable
- Parallel processing with 3 concurrent requests

### Request Headers
```python
"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36 (+https://github.com/Haxe18/redbull-editions-generator)"
```

The User-Agent includes the project URL to allow API administrators to identify and contact the project maintainer if needed.

## GitHub Actions Automation

The workflow (`update-editions.yml`) runs daily at 5:11 AM UTC and:
- Uses Python 3.12 and latest GitHub Actions (setup-python@v5)
- Caches dependencies and raw data for faster runs
- Detects changes in multiple files before committing
- Creates releases automatically on every change (not just weekly)
- Uses GitHub CLI for modern release management
- Can be manually triggered with options:
  - `limit`: Number of countries to process
  - `force`: Force reprocess all data (ignores cache)
- Uses `github-actions[bot]` for commits
- Includes changelog files in releases when available
- Dynamic versioning with timestamps (e.g., v2024.12.15-1430)

## Troubleshooting

### Collector Issues
- **No editions found**: Check if country has products on redbull.com
- **API errors**: Verify rate limiting and User-Agent header
- **Collection fails with Exit 1**:
  - Check network connectivity
  - Verify Red Bull API is accessible
  - Review error message for specific country/domain that failed
  - Note: Collector uses fail-fast - stops on first failure after retries
- **Duplicate countries**: Collector V2 automatically merges language versions

### Processor Issues
- **Gemini errors**: Check API key and model availability
- **API Key Expiration**: Renew your Gemini API key in .env file

### Exit Codes
- **0**: Success - all countries processed
- **1**: Failure - at least one country failed after retries (collector stops immediately)

## Dependencies

- `google-genai>=1.66.0` - Gemini AI API client
- `requests` - HTTP client for API calls
- `python-dotenv` - Environment variable management
- Python 3.11+ required