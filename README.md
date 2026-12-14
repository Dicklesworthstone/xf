# xf

<div align="center">
  <img src="xf_illustration.webp" alt="xf - Ultra-fast CLI for searching your X data archive">
</div>

<div align="center">

[![License: MIT](https://img.shields.io/badge/License-MIT%2BOpenAI%2FAnthropic%20Rider-blue.svg)](./LICENSE)

</div>

Ultra-fast CLI for searching and querying your X data archive with sub-millisecond latency.

<div align="center">
<h3>Quick Install</h3>

```bash
curl -fsSL "https://raw.githubusercontent.com/Dicklesworthstone/xf/main/install.sh?$(date +%s)" | bash
```

**Or via package managers:**

```bash
# macOS/Linux (Homebrew)
brew install dicklesworthstone/tap/xf

# Windows (Scoop)
scoop bucket add dicklesworthstone https://github.com/Dicklesworthstone/scoop-bucket
scoop install dicklesworthstone/xf
```

<p><em>Works on Linux, macOS, and Windows. Auto-detects your platform and downloads the right binary.</em></p>
</div>

---

## 🤖 Agent Quickstart (JSON)

**Use `--format json` in agent contexts.** stdout = data, stderr = diagnostics, exit 0 = success.

```bash
# 1) Index once (required before search)
xf index ~/x-archive

# 2) Search (machine-readable)
xf search "machine learning" --format json --limit 20

# 3) Archive stats (machine-readable)
xf stats --format json
```

## TL;DR

**The Problem**: X lets you download all your data, but actually *finding* anything in that archive is painful. The built-in HTML viewer is slow and clunky, there's no real search, and your data is scattered across separate files.

**The Solution**: `xf` indexes your X (formerly Twitter) data export and provides blazingly fast full-text search across tweets, likes, DMs, and Grok conversations—all from the command line.

### Why Use xf?

| Feature | What It Does |
|---------|--------------|
| **Sub-Millisecond Search** | Tantivy-powered full-text search with BM25 ranking |
| **Vector Similarity (default: hash)** | Finds content with overlapping vocabulary; best when queries share words with target content |
| **True Semantic Search (optional ML)** | Uses MiniLM embeddings when indexed with `--semantic` for synonym-level matching |
| **Hybrid Search** | Combines keyword + vector similarity (hash by default, ML when indexed with `--semantic`) |
| **Search Everything** | Tweets, likes, DMs, and Grok conversations in one place |
| **Rich Query Syntax** | Phrases, wildcards, boolean operators (`AND`, `OR`, `NOT`) |
| **DM Context** | View full conversation threads with search matches highlighted |
| **Multiple Formats** | JSON, CSV, compact, or colorized terminal output |
| **Privacy-First** | All data stays local on your machine—nothing sent anywhere |
| **Fast Indexing** | ~10,000 documents/second with parallel parsing |

Note: Semantic mode uses hash-based vocabulary similarity **by default**. Run `xf index --semantic` to build true semantic embeddings (MiniLM). If you switch modes, re-index so the vector index matches the embedder.

### Quick Example

```bash
# Index your archive (default: hash-based embeddings)
$ xf index ~/x-archive

# Optional: true semantic embeddings (downloads ~80MB on first use)
$ xf index ~/x-archive --semantic

# Search across everything (hybrid mode by default)
$ xf search "machine learning"

# Semantic search (vector similarity; true semantic if indexed with --semantic)
$ xf search "feeling overwhelmed at work" --mode semantic

# Keyword-only search (classic BM25)
$ xf search "rust async" --mode lexical

# Search only your DMs with full conversation context
$ xf search "meeting tomorrow" --types dm --context

# Export results as JSON
$ xf search "rust async" --format json --limit 50
```
---
## Prepared Blurb for AGENTS.md Files:
```
## xf — X Archive Search

Ultra-fast local search for X (Twitter) data archives. Parses `window.YTD.*` JavaScript format from X data exports. Hybrid search combining keyword (BM25) + vector similarity (hash by default; ML when indexed with `--semantic`) via RRF fusion.

### Core Workflow

```bash
# 1. Index archive (one-time, ~5-30 seconds)
xf index ~/x-archive
xf index ~/x-archive --force          # Rebuild from scratch
xf index ~/x-archive --only tweet,dm  # Index specific types
xf index ~/x-archive --skip grok      # Skip specific types
xf index ~/x-archive --semantic       # True semantic embeddings (MiniLM; slower)

# 2. Search
xf search "machine learning"          # Hybrid search (default)
xf search "feeling stressed" --mode semantic  # Vector similarity (hash default, ML if indexed with --semantic)
xf search "rust async" --mode lexical # Keyword-only (BM25)
xf search "meeting" --types dm        # DMs only
xf search "article" --types like      # Liked tweets only

Search Modes

--mode hybrid   # Default: BM25 + vector similarity (hash default, ML with --semantic index)
--mode lexical  # Keyword-only (BM25), best for exact terms
--mode semantic # Vector similarity (hash default, ML with --semantic index)

Search Syntax (lexical mode)

xf search "exact phrase"              # Phrase match (quotes matter)
xf search "rust AND async"            # Boolean AND
xf search "python OR javascript"      # Boolean OR
xf search "python NOT snake"          # Exclusion
xf search "rust*"                     # Wildcard prefix

Key Flags

--format json                         # Machine-readable output (use this!)
--format csv                          # Spreadsheet export
--limit 50                            # Results count (default: 20)
--offset 20                           # Pagination
--context                             # Full conversation (DM by default, or --types grok / tweet)
--since "2024-01-01"                  # Date filter (supports natural language)
--until "last week"                   # Date filter
--sort date|date_desc|relevance|engagement

Other Commands

xf stats                              # Archive overview (counts, date range)
xf stats --detailed                   # Full analytics (temporal, engagement, content)
xf stats --format json                # Machine-readable stats
xf tweet <id>                         # Show specific tweet by ID
xf tweet <id> --engagement            # Include engagement metrics
xf list tweets --limit 20             # Browse indexed tweets
xf list dms                           # Browse DM conversations
xf doctor                             # Health checks (archive, DB, index)
xf shell                              # Interactive REPL

Data Types

tweet (your posts), like (liked tweets), dm (direct messages), grok (AI chats), follower, following, block, mute

Storage

- Database: ~/.local/share/xf/xf.db (override: XF_DB env)
- Index: ~/.local/share/xf/xf_index/ (override: XF_INDEX env)
- Archive format: Expects data/ directory with tweets.js, like.js, direct-messages.js, etc.

Notes

- First search after restart may be slower (index loading). Subsequent searches <10ms.
- Semantic mode uses hash-based similarity by default. Run `xf index --semantic` for true semantic embeddings.
- --context shows the complete DM conversation around a match. Add --types grok for a Grok chat or --types tweet for an archived reply thread.
- All data stays local. No network access during search; optional model download only when you enable `--semantic`.
```

---

## Design Philosophy

`xf` is built around several core principles that inform every design decision:

### Local-First, Privacy-Always

Your social media history is deeply personal. `xf` processes everything locally:

- **No network calls during search**: Zero telemetry, no analytics, no "phone home" (optional model download only if you enable `--semantic`)
- **No cloud dependencies**: Works completely offline after installation
- **No API keys**: Unlike tools that query X's API, `xf` works entirely from your downloaded archive
- **Your data stays yours**: The SQLite database and search index live on your machine

### Zero-Configuration Similarity

Getting started should take seconds, not hours:

- **Sensible defaults**: Hybrid search, 20 results, colorized output—just works
- **Auto-detection**: Finds archive structure automatically, handles format variations
- **No model downloads by default**: The hash embedder means no waiting for ML model files (unless you opt into `--semantic`)
- **Platform detection**: Install script handles OS/architecture differences

### Composition Over Complexity

`xf` is designed to play well with Unix philosophy:

```bash
# Pipe to jq for custom JSON processing
xf search "machine learning" --format json | jq '.[] | .text'

# Count tweets by year
xf search "coffee" --format json --limit 1000 | jq -r '.[].created_at[:4]' | sort | uniq -c

# Export to clipboard (macOS)
xf tweet 1234567890 --format json | pbcopy

# Feed into other tools
xf search "interesting" --types like --format json | ./my-analysis-script.py
```

### Speed as a Feature

Performance isn't an afterthought—it's a core feature:

- **Sub-millisecond lexical search**: Faster than you can blink
- **Memory-mapped indices**: OS-level caching, minimal RAM overhead
- **Parallel everything**: Parsing, indexing, embedding generation
- **Lazy initialization**: Pay only for what you use

## How xf Compares

| Feature | xf | X's HTML Viewer | grep/ripgrep | Elasticsearch |
|---------|-----|-----------------|--------------|---------------|
| Full-text search | ✅ BM25 + vector similarity (hash default; ML optional) | ❌ None | ⚠️ Basic regex | ✅ Full |
| Similarity search | ✅ Hash embedder | ❌ | ❌ | ⚠️ With plugins |
| Search speed | ✅ <10ms | ❌ Manual scrolling | ⚠️ Depends on size | ✅ Fast |
| Setup time | ✅ ~10 seconds | ✅ Just open HTML | ✅ None | ❌ Hours |
| Dependencies | ✅ Single binary | ✅ Browser | ✅ None | ❌ JVM, config |
| Offline use | ✅ Fully offline | ✅ | ✅ | ⚠️ Usually |
| Privacy | ✅ 100% local | ✅ | ✅ | ⚠️ Depends |
| DM search | ✅ With context | ❌ | ⚠️ Raw files | ✅ If indexed |
| Date filtering | ✅ Natural language | ❌ | ❌ | ✅ |
| Export formats | ✅ JSON/CSV/text | ❌ | ⚠️ Raw text | ✅ |

**When to use xf:**
- You want fast, comprehensive search across your entire archive
- You value privacy and want everything local
- You want similarity search without cloud APIs
- You prefer CLI tools that compose with Unix pipelines

**When xf might not be ideal:**
- You only need to find one specific tweet (just Ctrl+F in the HTML viewer)
- You need real-time access to X (use the app/website)
- You want collaborative features (xf is single-user by design)

## Origins & Authors

This project was created by Jeffrey Emanuel after realizing that X's data export, while comprehensive, lacks any useful search functionality.

- **[Jeffrey Emanuel](https://github.com/Dicklesworthstone)** - Creator and maintainer

## Getting Your X Data Archive

Before using `xf`, you need to download your data from X. Here's the complete process:

### Step 1: Request Your Archive

1. **Log into X** at [x.com](https://x.com) or [twitter.com](https://twitter.com)
2. **Navigate to Settings**:
   - Click "More" (...) in the left sidebar
   - Select "Settings and Support" -> "Settings and privacy"
   - Or go directly to: [x.com/settings/download_your_data](https://x.com/settings/download_your_data)
3. **Request your archive**:
   - Under "Download an archive of your data", click "Request archive"
   - You may need to verify your identity (password, 2FA)
   - Select what data you want (recommend "All data" for complete archive)

### Step 2: Wait for Processing

X needs time to compile your archive:
- **Typical wait time**: 24-48 hours (can be longer for large accounts)
- You'll receive an **email notification** when it's ready
- You can also check the same settings page for status updates
- The link expires after a few days, so download promptly!

### Step 3: Download and Extract

1. **Download**: Click the link in your email or on the settings page
   - File will be named something like `twitter-2026-01-09-abc123.zip`
   - Size varies: typically 50MB to several GB depending on your activity and media
2. **Extract**: Unzip the archive to a folder
   ```bash
   unzip twitter-2026-01-09-abc123.zip -d ~/x-archive
   ```

### Earlier Twitter archives

If your export contains `data/js/user_details.js` and monthly files such as `data/js/tweets/2012_03.js`, it uses Twitter’s original Grailbird format. `xf index old-archive.zip` and `xf index /path/to/extracted-archive` both import its account and tweets. The importer compares the monthly files with `data/js/tweet_index.js` before rebuilding the index.

### What's Inside the Archive

Your extracted archive contains:

```
x-archive/
├── Your archive.html      # Browser viewer (open this to explore manually)
├── data/
│   ├── tweets.js          # Timeline posts
│   ├── twitter-circle-tweet.js  # Posts shared with your Twitter Circle (if any)
│   ├── deleted-tweets.js  # Deleted posts retained in the export (if any)
│   ├── like.js            # Tweets you've liked
│   ├── direct-messages.js # DM conversations
│   ├── follower.js        # Your followers
│   ├── following.js       # Accounts you follow
│   ├── grok-chat-item.js   # Grok AI chats (if any)
│   ├── account.js         # Account info
│   ├── profile.js         # Profile data
│   └── ...                # Many other data files
└── assets/
    └── images/            # Media files (can be large!)
```

The data files use a JavaScript format like:
```javascript
window.YTD.tweets.part0 = [
  { "tweet": { "id": "123...", "full_text": "Hello world!", ... } },
  ...
]
```

`xf` knows how to parse this format and extract all your content.

### ⚠️ Important: What's NOT in Your Archive

Your X data archive only contains **your own data**—content you created or directly interacted with. This is a limitation of X's export, not xf.

**What IS included:**
| Data Type | Description |
|-----------|-------------|
| Your tweets | Everything you posted (including replies you made to others) |
| Your likes | Tweets you liked (with full text if available) |
| Your DMs | Direct message conversations you participated in |
| Your Grok chats | Conversations with Grok AI |
| Followers/Following | Lists of accounts (usernames only, not their tweets) |

**What is NOT included:**
| Data Type | Why It's Missing |
|-----------|------------------|
| **Replies to your tweets** | Other people's replies are *their* data, not yours |
| **Quote tweets of you** | Same reason—belongs to whoever quoted you |
| **Mentions of you** | Tweets mentioning @you are owned by others |
| **Others' tweets** | You only get tweets you liked, not random tweets you viewed |
| **Analytics/impressions** | Detailed view counts aren't in the standard export |

**Why this matters:** If you're hoping to find "what did people say in response to my tweet about X?"—that data isn't in your archive. You'd need to use the X API or third-party tools to fetch replies in real-time.

**What you CAN do:**
- Search your own replies to others: `xf search "query" --replies-only`
- Find conversations in your DMs: `xf search "topic" --types dm --context`
- See tweets you engaged with via likes: `xf search "topic" --types like`

## Installation

### Quick Install (Recommended)

**Recommended: Homebrew (macOS/Linux)**
```bash
brew install dicklesworthstone/tap/xf
```

**Windows: Scoop**
```powershell
scoop bucket add dicklesworthstone https://github.com/Dicklesworthstone/scoop-bucket
scoop install dicklesworthstone/xf
```

**Alternative: Install Script**
The easiest way to install without a package manager is using the install script, which downloads a prebuilt binary for your platform:

```bash
curl -fsSL "https://raw.githubusercontent.com/Dicklesworthstone/xf/main/install.sh?$(date +%s)" | bash
```

**With options:**

Easy mode (auto-update PATH in shell rc files):

```bash
curl -fsSL "https://raw.githubusercontent.com/Dicklesworthstone/xf/main/install.sh?$(date +%s)" | bash -s -- --easy-mode
```

Install specific version:

```bash
curl -fsSL "https://raw.githubusercontent.com/Dicklesworthstone/xf/main/install.sh?$(date +%s)" | bash -s -- --version v0.1.0
```

Install to /usr/local/bin (system-wide, requires sudo):

```bash
curl -fsSL "https://raw.githubusercontent.com/Dicklesworthstone/xf/main/install.sh?$(date +%s)" | sudo bash -s -- --system
```

Build from source instead of downloading binary:

```bash
curl -fsSL "https://raw.githubusercontent.com/Dicklesworthstone/xf/main/install.sh?$(date +%s)" | bash -s -- --from-source
```

> **Note:** If you have [gum](https://github.com/charmbracelet/gum) installed, the installer will use it for fancy terminal formatting.

The install script:
- Automatically detects your OS and architecture
- Downloads the appropriate prebuilt binary
- Verifies SHA256 checksums for security
- Falls back to building from source if no prebuilt is available
- Offers to update your PATH

### From Source (requires Rust nightly)

This project uses Rust Edition 2024 features and requires the nightly toolchain. The repository includes a `rust-toolchain.toml` that automatically selects the correct toolchain.

```bash
# Install Rust nightly if you don't have it
rustup install nightly

# Install directly from GitHub
cargo +nightly install --git https://github.com/Dicklesworthstone/xf.git
```

### Manual Build

```bash
git clone https://github.com/Dicklesworthstone/xf.git
cd xf
# rust-toolchain.toml automatically selects nightly
cargo build --release
cp target/release/xf ~/.local/bin/
```

### Prebuilt Binaries

Prebuilt binaries are available for:
- Linux x86_64 (`x86_64-unknown-linux-gnu`)
- Linux ARM64 (`aarch64-unknown-linux-gnu`)
- macOS Intel (`x86_64-apple-darwin`)
- macOS Apple Silicon (`aarch64-apple-darwin`)

Download from [GitHub Releases](https://github.com/Dicklesworthstone/xf/releases) and verify the SHA256 checksum.

## Quick Start

### 1. Index your archive

```bash
xf index ~/x-archive
```

This parses all your data and builds a searchable index. On a typical archive, this takes 10-30 seconds.

### 2. Search!

```bash
# Basic search
xf search "machine learning"

# Search only tweets
xf search "python" --types tweet

# Search DMs
xf search "meeting" --types dm

# Search likes
xf search "interesting article" --types like

# JSON output
xf search "rust" --format json

# Limit results
xf search "AI" --limit 5
```

## Commands

### `xf import <zip_file>`

Extract an X archive `.zip` and index it in one step. Later imports merge records for the same account. On this command, `--force` replaces the extracted files.

```bash
xf import ~/Downloads/twitter-archive.zip

# Customize extraction directory
xf import ~/Downloads/twitter-archive.zip -o ~/my_x_history

# Extract only (skip auto-indexing)
xf import ~/Downloads/twitter-archive.zip --no-index

# Return one structured extraction and indexing report
xf import ~/Downloads/twitter-archive.zip --format json
```

Structured import output includes the source ZIP, extraction directory, extracted
file and byte counts, and a nested `index` report. With `--no-index`, `index` is
`null` and no database or search index is created.

### `xf index <archive_path>`

Index an X data archive directory (or `.zip` file directly). Each database and search index pair belongs to one account. To keep another account searchable separately, pass a different pair of `--db` and `--index` paths when indexing and searching.

When an existing database is paired with a missing or empty search index, `xf`
restores every retained searchable record. `--only` and `--skip` still apply to
the incoming archive records; previously indexed types remain searchable.

Repeat imports compare tweets, likes, DMs, Grok messages, and bookmarks after
resolving missing fields and Note bodies. Only new or revised records go back
through the keyword index. The progress display counts those changes, while
the completion report counts the entire retained archive. If nothing searchable
changed, an up-to-date keyword index keeps its generation and existing readers
can continue using it. Use `--force` for a complete replacement.

`--skip` always excludes types from the incoming selection, even when combined
with `--only`. For example, `--only all --skip dm,grok` imports all other types.
Either CLI selection flag overrides `indexing.skip_types` defaults. Without
those flags, every configured type name is validated; misspellings and an empty
final selection (including `skip_types = ["all"]`) fail before changing the
database or search index. `xf config --set indexing.skip_types=dm,grok` also
validates names before saving them.

Incremental imports also preserve a like's previously archived text and URL
when a later export contains only its ID or empty fields. A new nonempty body
or URL replaces that field. This keeps recovered likes and dependent bookmarks
searchable across partial exports; real text revisions still invalidate their
old embeddings. `--force` starts a new archive and does not recover values from
the cleared database.

Bookmarks resolve their text from the selected account's stored posts, with
liked-post text as a fallback. Their derived `full_text` includes the same
expanded links, attachment descriptions, and attributed quoted or retweeted
content used when searching the source post. The source tweet's authored
`full_text` stays unchanged. Partial imports refresh retained bookmarks even
when no bookmark file is supplied, so a changed link or referenced body updates
keyword results and invalidates the bookmark's old vectors. Reindex an existing
archive to enrich bookmarks imported by an earlier version.

Overlapping copies of the same tweet revision also retain known reply parents
and recipient metadata when a later export omits them. Thread navigation,
reply filters, and exports keep those relationships. Explicit conflicting
reply targets remain authoritative, and metadata is only recovered for
matching tweet revisions.

Retweet identity follows archived status objects or the flattened
`RT @handle: ...` form, rather than the viewer's `retweeted` action flag. An
original post that you reposted can therefore still recover its separately
archived full Note body. Reimporting an archive corrects earlier classifications
and preserves missing reply and media metadata when the status ID, timestamp,
and body or saved preview still match.

```bash
xf index ~/Downloads/x-archive

# Force re-index (clear existing data)
xf index ~/Downloads/x-archive --force

# Build static semantic embeddings with Potion128M
xf index ~/Downloads/x-archive --model potion-multilingual-128M

# Build quality transformer embeddings (MiniLM; downloads ~80MB on first use)
xf index ~/Downloads/x-archive --semantic

# Build two-tier progressive embeddings (fast + quality)
xf index ~/Downloads/x-archive --two-tier

# Choose both tiers explicitly (tier model flags also enable two-tier mode)
xf index ~/Downloads/x-archive --fast-model potion-multilingual-128M --quality-model nomic-embed-text-v1.5

# Index with EmbeddingGemma at 256 dimensions (downloads model files on first use)
xf index ~/Downloads/x-archive --model embeddinggemma-300m --dimensions 256 --sync-embeddings

# Semantic search reuses the indexed model and dimension from the local cache
xf search "finding an apartment" --mode semantic

# Index only specific data types
xf index ~/Downloads/x-archive --only tweet,like,bookmark

# Skip certain data types
xf index ~/Downloads/x-archive --skip dm,grok
```

`--fast-model` and `--quality-model` override their corresponding
`semantic.two_tier` configuration and `XF_TWO_TIER_*_MODEL` environment values.
An unspecified tier uses its configured model, then defaults to hash for the
fast tier or MiniLM for the quality tier. `--model` selects one embedding pass
and cannot be combined with two-tier options. Configuring tier names alone
does not change single-tier indexing.

Without `--dimensions`, each model keeps its native width; the two tiers can
have different widths. An explicit width applies to both tiers and must be
supported by both models. Model names and dimension compatibility are checked
before archive changes, model downloads, or background submission. These rules
are the same with `--sync-embeddings` and with daemon background jobs.

Synchronous two-tier indexing attempts both models independently. A successful
tier remains available if its peer fails; `xf` reports which pass failed and exits
nonzero. Generation or database publication failures preserve that tier's previous
vectors. If only a vector-file write fails, the completed SQLite embeddings remain
available for recovery, and an older cache is rejected by its generation check.

After a successful full embedding pass, later imports can reuse that pass
without loading the model or replacing its vectors. Each tier checks its model,
width, pipeline revision, and database generations, then verifies a streaming
digest of the searchable inputs. Changing engagement counts alone needs no new
embeddings. A missing or stale vector file can be recreated from SQLite. The
first run against an older database establishes the digest.

For automation, `xf index ~/Downloads/x-archive --no-embeddings --format json`
returns one completion report with `operation: "index"`, the source and storage
paths, account identity, total indexed documents, stored archive statistics, and
elapsed milliseconds. These counts describe the complete retained archive after
indexing, including records from earlier imports. The `embeddings.status` is
`skipped`, `completed`, or `queued`; queued work includes `job_id` and
`estimated_docs`. Use `xf daemon status` to check background completion.

Both `index` and `import` support `json`, `json-pretty`, `jsonl`, `toon`, and `csv`
reports. JSONL emits one completion record; CSV emits a header and one row with
nested fields flattened into dotted column names. Machine output remains clean
with `--verbose`, and `--quiet` still returns the report. A failed operation exits
nonzero, describes the error on stderr, and emits no success report.

### `xf search <query>`

Search the indexed archive.

An explicit trailing `*` searches word prefixes throughout the complete archived
text, including the tail of a restored long-form Note or Grok message. For example,
`xf search "astro*" --mode lexical` finds `astronomy`, and
`xf search 'text:ASTRO* AND "space research"' --mode lexical` combines a prefix
with an exact phrase. Prefixes use the index's text normalization and also work
with SQLite fallback, collection filters, date bounds, and pagination. Existing
indexes work immediately; no rebuild is required. Quoted text and exact `id:` or
`type:` fields keep their usual meanings.

```bash
# Basic search (hybrid mode by default)
xf search "your query"

# Search modes
xf search "query" --mode hybrid    # Default: combines keyword + vector similarity
xf search "query" --mode lexical   # Keyword-only (BM25)
xf search "query" --mode semantic  # Vector similarity
xf search "query" --mode two-tier  # Progressive fast + quality vector blending

# Cross-encoder / lexical reranking
xf search "query" --rerank --reranker hash-reranker --rerank-top 50

# Filter by type
xf search "query" --types tweet,dm,bookmark

# Pagination & sorting
xf search "query" --limit 20 --offset 40 --sort date

# Output formats
xf search "query" --format json
xf search "query" --format jsonl
xf search "query" --format toon
xf search "query" --format csv
xf search "query" --format compact

# DM context: show full conversation with matches highlighted
xf search "meeting" --types dm --context
xf search "meeting" --types dm --context --format json
xf search "debugging" --types grok --context --format json
xf search "release" --types tweet --context --format json
```

Tweet context groups the archived replies under `thread_id`, including siblings whose shared parent is missing from the archive. Each entry in `messages` contains the full archived `tweet`. `is_match` marks the hits on the requested page.

To search one conversation, copy its `conversation_id` from `xf list conversations --format json`, then run `xf search "meeting" --conversation "$conversation_id"`. The restriction applies before keyword and vector ranking, reranking, and pagination in every search mode. To find what one person wrote across direct and group conversations, run `xf search "meeting" --sender "$sender_id"`. Combine `--sender` and `--conversation` to search that person's messages in one conversation. To search both sides of conversations with an account, including groups where they appear only in membership events, use `--participant ID`. For example, `xf search "meeting" --participant 123 --sender 456` finds what account 456 wrote in rooms that included 123. These filters default to `--types dm`. Add `--context` to read the whole conversation with just the matching messages marked.

To search one Grok chat, use `xf search "debugging" --types grok --conversation "$chat_id"`. Copy the exact `chat_id` from a Grok search result's metadata or `xf list grok --format json`. Add `--sender "$role"` to restrict the results to the exact archived sender value, or use that flag alone to search the role across chats. `--context` includes the complete selected chat and marks only the matching messages. Grok chat and sender restrictions also work with `search-all` and the local HTTP API. `--participant` applies only to DMs; conversation and sender filters require one message type at a time.

Filter tweets by their archived language, hashtag entities, attachments, and retweet status:

```bash
xf search "*" --mode lexical --hashtag rust --lang en --no-retweets
xf search "holiday" --media photo --since "2024-01-01"
xf search "launch" --lang en,es --hashtag release --hashtag announcement
xf search "demo" --media video --retweets-only
xf search "notes" --media none --context
```

These flags imply `--types tweet`; combining them with other types or DM/Grok identity filters reports an error. Repeated or comma-separated languages and hashtags match any value within that category, while different categories must all match. Hashtags are exact, case-insensitive entity matches, with an optional leading `#`. Language filtering uses the archived language code and excludes tweets with no saved language. `--media` accepts `any`, `photo`, `video`, `gif`, or `none`; videos and animated GIFs are distinct. `--no-retweets` selects original posts even when others have retweeted them, while `--retweets-only` selects archived retweets. Both can be combined with reply and date filters.

The metadata restrictions apply before ranking, reranking, and pagination in every search mode, including both two-tier phases, `search-all`, and the SQLite fallback. They use the stored archive immediately, including with existing search indexes; no reindex is required. With `--context`, matching tweets select their complete archived reply threads, so surrounding context may contain tweets that do not match the filters.

Use `--reply-to` to find posts addressed to an account and `--mention` to find
archived mention entities, including replies whose visible text omits the handle:

```bash
xf search "release" --reply-to @alice --mention bob
xf search "*" --mode lexical --reply-to id:9007199254740993
xf search "meeting" --mention @alice,@bob --since "last year"
```

Handles match exactly, ignoring ASCII case and an optional leading `@`.
`id:<digits>` selects an exact archived account ID and remains valid when a handle
has changed; IDs retain every digit, including leading zeroes. Bare numeric
selectors are handles. Each flag accepts repeated or comma-separated alternatives;
reply and mention restrictions combine with each other and with the other tweet
filters. Matching uses archived reply targets and mention entities, not body text,
display names, or the ID of the post being replied to. Missing account metadata
does not match. Both flags imply tweet-only search and work with `search-all`,
the HTTP API, and cached shell refinement without rebuilding indexes.

**Search Modes:**

| Mode | Best For | How It Works |
|------|----------|--------------|
| `hybrid` | General use (default) | Combines keyword + vector similarity via RRF (`K = 60`) |
| `lexical` | Exact terms, boolean queries | Classic BM25 keyword matching (falls back to SQLite FTS5 if Tantivy index is absent) |
| `semantic` | Similar wording | Vector similarity (`XFVI` mmap + SIMD `f16` dot product) |
| `two-tier` | Progressive refinement | Blends fast embeddings (`vector.fast.idx`) with quality embeddings (`vector.quality.idx`) |

Run `xf config --set search.fuzzy=true` to match unquoted terms within one character edit, including adjacent transpositions. This applies to Tantivy keyword matching in both `xf search` and `xf shell`. Queries containing double quotes retain exact phrase matching. The SQLite FTS5 fallback uses its usual keyword matching.

Search uses an available warm daemon before loading local embedding weights. `--daemon` requires daemon inference and reports embedding or reranking failures; `--no-daemon` keeps inference in the current process. Automatic mode can fall back to an installed local model, or to keyword results in hybrid search. Query vectors must match the indexed model and dimension, and invalid daemon responses are rejected before ranking.

In `two-tier` mode, interactive text output displays a usable fast-results page immediately, then displays the final ranking after quality refinement. Both pages use the requested type/date/reply filters, sorting, offset, and limit; optional reranking applies to the final ranking. Quality refinement has a 500 ms budget by default, including quality index/model loading and inference. If the deadline expires or optional quality inference fails, search retains the fast results. Piped output, machine formats, quiet mode, and DM context output produce only the final result set.

Adjust the budget with `xf config --set semantic.two_tier.quality_timeout_ms=1000` or `XF_TWO_TIER_QUALITY_TIMEOUT_MS`. A value of `0` skips optional quality work. `--quality-only` and queries without a usable fast page still require the quality tier, including when filters or an offset exclude all fast results. A zero result limit performs no quality inference. Each phase checks its archive and embedding generations before publication, so an index replacement cannot silently mix old and new rankings.

**Query syntax:**
- Simple terms: `machine learning`
- Phrases: `"exact phrase"`
- Boolean: `rust AND async`
- Exclusion: `python NOT snake`

In hybrid and two-tier searches, explicit Boolean operators, exclusions, field
selectors, quoted phrases, and prefixes constrain which records can appear.
For example, `xf search 'python NOT snake'` ranks only matching records, even
when an excluded post has the closest vector. Plain prompts such as
`python programming` can still find related records with no keyword match.
Semantic-only search treats the whole query as text.

### `xf stats`

Show archive statistics and temporal/engagement analytics.

```bash
xf stats

# JSON or TOON output
xf stats --format json
xf stats --format toon

# Detailed breakdown (temporal, engagement, content)
xf stats --detailed
```

### `xf tweet <id>`

Show details for a specific tweet. For attachments, `xf tweet` shows the path inside the archive when it can match the file, with a playback URL or image URL as a fallback. The JSON output and tweet exports include available alt text, video bitrates and playback variants. Paths start at the archive root (for example, `data/tweets_media/123-photo.jpg`) and work for extracted folders and ZIP members. Indexing a ZIP reads attachment names without unpacking the media. Overlapping exports of the same status revision preserve attachment paths, video variants, alt text, and expanded links. A recovered path is relative to the archive that contained the attachment.

```bash
xf tweet 1234567890

# Show engagement metrics, replies, or full thread
xf tweet 1234567890 --engagement
xf tweet 1234567890 --replies
xf tweet 1234567890 --thread
```

You can pass the `thread_id` from a tweet-context search directly to
`xf tweet <thread_id> --thread`, including when that parent post is absent from
the archive. The command returns the archived replies, branches, and descendants
in chronological order; it does not invent a record for the missing parent.

### `xf list <target>`

Browse indexed records (`tweets`, `likes`, `dms`, `conversations`, `bookmarks`, `grok`, `account`, `followers`, `following`, `blocks`, `mutes`, `files`, `types`).

`xf list conversations` shows the latest archived group name and all participants seen in messages or membership events, including former members. Use `xf list conversations --participant 42 --limit 5` to list the five most recent conversations containing that exact archived user ID. Groups with only membership or rename events have a message count of zero. Re-index your archive to add these details to an existing database.

DM records preserve the original `media_urls` and a `media_paths` mapping from each matched URL to its attachment inside the archive, such as `data/direct_messages_media/123-photo.jpg` or `data/direct_messages_group_media/456-clip.mp4`. Search results, message listings, shell result pages and details, conversation context, and HTML and Markdown transcripts show the local path when available and the original URL otherwise. Messages with attachments and an empty body remain visible; `--quiet` suppresses attachment lines in CLI text output. JSON and CSV exports retain both fields. Paths are relative to the archive that contained the attachment. Re-index to recover these mappings from an existing archive; `xf index archive.zip --only dm` reads the packaged filenames without unpacking the media.

The schema 20 upgrade marks older keyword indexes for a metadata refresh, including databases already upgraded to schema 19. Run `xf doctor --fix` or reindex to rebuild the keyword index with attachment fields. Message bodies, embedding inputs, and existing vector slots remain unchanged by this metadata repair.

```bash
xf list tweets --limit 20
xf list bookmarks --limit 20
xf list dms --limit 10
xf list account --format json
```

### `xf export <target>`

Export indexed records (`tweets`, `likes`, `dms`, `conversations`, `bookmarks`, `grok`, `followers`, `following`, `blocks`, `mutes`) in `json`, `jsonl`, `csv`, or `toon`. JSON, JSONL and CSV stream from a single SQLite snapshot. Use `xf export all --format jsonl` for a combined stream with a type on each record. File output replaces an existing export after the complete archive has been written.

Use `conversations` to export group names, observed participants, message counts, and first and last message dates. Groups with only membership or rename events appear here with zero messages. Combined exports include these summaries alongside individual DMs, joined by `conversation_id`. To export one transcript, use `export dms --conversation <conversation_id>` or `export grok --conversation <chat_id>`. The transcript starts at the oldest message and includes up to `--limit N` messages when specified. Grok exports retain the full timestamps, sender roles, and mode for every selected message; `chat_id` is available in Grok search results under `metadata`.

```bash
xf export tweets --format jsonl -o tweets.jsonl
xf export bookmarks --format toon
xf export conversations --format jsonl -o conversations.jsonl
xf export dms --conversation 123-456 --format jsonl -o transcript.jsonl
xf export grok --conversation chat-123 --format jsonl -o grok-transcript.jsonl
xf export likes --format csv -o likes.csv
```

Use `--since` and `--until` to export tweets, DMs, or Grok messages in an inclusive
date range. Both accept the same natural-language dates as search; a date-only
`--until` includes the full day, and explicit timestamps retain nanosecond
precision. The range is applied before `--limit`. A selected conversation stays
in oldest-first transcript order; other exports retain their normal listing order.

```bash
xf export tweets --since "2025-01-01" --until "2025-01-31" --format jsonl -o january.jsonl
xf export dms --conversation 123-456 --since "last week" --limit 100 --report html -o recent-chat.html
xf export all --since "2025-01-01" --format json -o dated-archive.json
```

Date-bounded `all` exports include matching tweets and individual DM and Grok
messages. Undated collections and conversation summaries are empty, preserving
the combined output's section names without assigning dates to undated records.
Applying a date range directly to likes, bookmarks, followers, following, blocks,
mutes, or conversation summaries reports an error. Invalid or reversed bounds
leave any existing destination file intact.

Use `--report html` for a self-contained report you can open offline, or `--report markdown` for a readable text copy. Reports support the same collections, limits, and chronological DM and Grok transcripts as data exports.

Date-bounded reports display the inclusive UTC range and explain omitted undated
sections. JSON, JSONL, CSV, TOON, HTML, and Markdown all apply the same selection.

```bash
xf export all --report html -o archive.html
xf export dms --conversation 123-456 --report markdown -o transcript.md
xf export grok --conversation chat-123 --report html -o grok-transcript.html
```

### `xf doctor`

Run archive, SQLite, FTS5, Tantivy, and vector index diagnostics.

```bash
xf doctor
xf doctor --fix
xf doctor --format json
```

### `xf shell`

Start the interactive REPL with history, tab completion, mode switching (`:mode`), and variable expansion.

```bash
xf shell
```

Use `xf shell --daemon` to require the model server for inference, or `xf shell --no-daemon` to keep inference local. The default follows the configured daemon preference.

Switch to `:mode two-tier` to preview fast results while the quality tier refines the ranking. The shell reads `semantic.two_tier` settings at startup. Optional quality timeouts or failures retain the fast ranking. The preview is omitted from command pipelines and redirected output. The shell applies the configured `search.min_score` to both the preview and the cached results used by `more`, `refine`, and `export`. If no fast result passes the cutoff, the shell waits for quality even with a zero optional-refinement budget.

Refine the cached results by text, type, inclusive date bounds, or reply status. These filters use the same date and reply rules as `xf search`; undated likes and bookmarks are excluded when a date bound is supplied. The shell checks archived timestamps when a boundary falls within an indexed second. If the archive changed before that check, rerun the search to refresh its results.

Tweet refinement also accepts `--lang`, `--hashtag`, `--media`, `--retweets-only`, and `--no-retweets`, with the same values and tweet-only scope as one-shot search. It preserves the cached ranking and scores, resets pagination to the beginning, and checks the archive generation before using saved metadata. Invalid filters or a changed archive leave the cached results and selection intact. These refinements do not change the scope of later searches.

Account refinement uses the same `--reply-to` and `--mention` selectors, for
example `search release | refine --reply-to @alice --mention id:000123`.

```text
search release | refine --lang en,es --hashtag rust --no-retweets
refine --media video
```

```text
:mode two-tier
search rust
refine --types tweet,dm --since "last month" --no-replies
more
show 1
search async | refine "rust | async" --types tweet | export jsonl
```

Quoted text can contain spaces and literal pipes. A failed refinement leaves the cached results and selection intact. New searches refresh the keyword index before retrieving or hydrating results. If the index is missing or unreadable, the shell searches SQLite and picks up the repaired index on a later query, including configured typo tolerance.

Store reusable query text with `set topic rust async` or `set $topic rust async`.
Assignments expand variables in their values, so `set $topic $topic programming`
extends the existing value. Use `search "$topic"` to search that value as a
phrase. Single quotes or a backslash before `$` keep a dollar expression literal:
`refine '$price'` and `refine \$100` search the cached text without looking up a
variable or numbered result. Variable values expand once and cannot add new
commands to a pipeline.

The shell honors `semantic.rerank`, `semantic.reranker`, and `semantic.rerank_top`. Reranking applies to the final results after the score cutoff. It uses the session’s daemon policy and keeps loaded local reranker weights warm across queries.

The shell retains the complete final ranking, including matches beyond the first page. `more`, `refine`, `export`, and numbered references use that snapshot; background quality work cannot reorder it after the search returns.

Use `:participant <id>` to search DMs in every room where an account was a participant, including messages from other people. Use `:sender <id>` to search only messages authored by an exact account and `:conversation <id>` to select one room. Combine these filters in any search mode. For example, `:participant 123` followed by `:sender 456` searches what 456 wrote in rooms that included 123. `list conversations --participant ID` lists matching rooms with their IDs, counts, and archived group names. The prompt displays each active filter. Changing a filter clears the previous selection and pages. Use `:participant all`, `:sender all`, or `:conversation all` to clear that filter independently. An empty selection returns no results even when models are unavailable.

Use `refine --conversation ID`, `refine --sender ID`, or `refine --participant ID` to narrow the current ranking. For example, `search meeting | refine --participant 123 --sender 456` keeps messages written by 456 in rooms that included 123. If the archive has changed since the search, run it again before refining by participant.

For Grok, select `:type grok` before setting `:conversation <chat_id>` or `:sender <role>`. Clear active filters before switching between Grok and DM searches. To narrow an existing result snapshot, use `refine --types grok --conversation <chat_id> --sender <role>`; it preserves the cached order and does not run a new search. Omitting `--types grok` from message refinement retains the DM default.

Use `context 3` to read the full archived DM conversation or tweet thread for result 3 in chronological order. The `>` marker identifies the selected result. After `show 3`, `context` opens the same conversation or thread. Use `more` to continue paging through the search results.

### `xf models`

List and inspect models, or download an embedder or reranker before working offline.

```bash
xf models list
xf models list --available
xf models list --type reranker
xf models info hash-fnv1a-384
xf models info flashrank
xf models download potion-multilingual-128M
xf models download static-retrieval-mrl-en-v1
xf models download nomic-embed-text-v1.5
xf models download flashrank-nano
xf models download mxbai-rerank-xsmall-v1
xf models download google/embeddinggemma-300m --format json
```

`download` accepts the same model aliases as indexing and search. It checks every artifact's size and content checksum, validates the tokenizer, and publishes the complete staged files into the cache used by that backend. Failed downloads leave the previous installation usable. Running it again verifies and reuses an intact installation without network access. The command prints the installed path; `--format json` also reports the repository revision, file count, and byte count.

`list --available` shows supported models with complete local files, together with built-in models that need no download. `info` accepts the same aliases as `download`. Rerankers appear in both commands with their own category.

`potion-retrieval-32M` remains inspectable, but this build's pinned Model2Vec backend supports only `potion-multilingual-128M`. Downloading or loading Potion32M returns an actionable error before accessing model files or the network. Use `potion-multilingual-128M` or `static-retrieval-mrl-en-v1` instead.

FastEmbed downloads respect `FASTEMBED_CACHE_DIR` and `HF_HOME`, matching indexing and offline search. For a gated repository, accept its model license on Hugging Face and set `HF_TOKEN` or use your saved Hugging Face login. Search, shell queries, and daemon inference continue to use local files only. Run `xf models download --help` for supported names, and use `xf benchmark` for retrieval benchmarks.

### `xf daemon`

Manage the background model server and its embedding jobs. Use `--db` to select the archive. With the daemon running, `submit` builds vectors directly from the indexed database, including after an import with `--no-embeddings`. A new submission supersedes unfinished passes for that archive. After the daemon exits, `status` still shows the archive’s recorded job IDs and progress, and `cancel` can retire interrupted passes.

Every selected model and dimension override is validated before a submission can
replace existing jobs. An unknown model, unsupported backend, or incompatible
dimension leaves queued and running work and published vectors intact. In
two-tier mode, both models must pass this check before either pass is replaced.

```bash
xf daemon status
xf daemon start
xf --db archive.db --index archive-index daemon submit --model embeddinggemma-300m --dimensions 256
xf --db archive.db --index archive-index daemon submit --two-tier
xf --db archive.db --index archive-index daemon submit --fast-model hash --quality-model nomic-embed-text-v1.5 --dimensions 256
xf --db archive.db daemon cancel --slot quality  # Keep the fast pass running
xf --db archive.db daemon cancel                 # Cancel all active passes for this archive
xf daemon stop
```

Search, indexing, and daemon commands read `socket_path` from the `[daemon]` section of the user or system `daemon.toml`. The environment variable `XF_DAEMON_SOCKET` overrides the file, and `XF_DAEMON_SOCK` is an alias used when the longer name is unset. If you start the daemon with an explicit `--socket` or a nonstandard `--config` file, set `XF_DAEMON_SOCKET` to the daemon’s socket path for subsequent client commands.

For a custom socket such as `/tmp/archive.sock`, the daemon records its PID in `/tmp/archive.sock.pid`. The socket and PID each have a `.lock` file that stays on disk between runs. The operating system releases those locks when the daemon exits. A second start on the same socket reports an error while the first daemon is running or finishing accepted jobs.

### `xf benchmark`

Run search and embedding performance benchmarks.

```bash
xf benchmark --corpus tests/fixtures/perf_corpus
```

### `xf robot-docs`

Emit machine-readable CLI and schema documentation for AI agents.

```bash
xf robot-docs
xf robot-docs --section schemas
```

### `xf config`

Manage configuration.

```bash
# Show current config
xf config --show

# Update config values
xf config --set search.default_limit=50
xf config --set semantic.rerank=true
```

### `xf update`

Check for updates.

```bash
xf update
```

### `xf completions <shell>`

Generate shell completions.

```bash
# Bash
xf completions bash > ~/.local/share/bash-completion/completions/xf

# Zsh
xf completions zsh > ~/.zfunc/_xf

# Fish
xf completions fish > ~/.config/fish/completions/xf.fish
```

### Local HTTP search

Run `xf serve` to let a local application search an indexed archive. The server listens on `127.0.0.1` and requires the bearer token from `XF_SERVE_TOKEN` on every search request. Set the token in both the server and client environments. Use `--db` and `--index` to choose the archive.

```bash
export XF_SERVE_TOKEN="$(openssl rand -hex 32)"
xf --db archive.db --index archive.idx serve --port 8787

# Search both accounts through the same endpoint
xf serve --port 8787 --source personal.db personal.idx --source work.db work.idx
```

From a client with the same token:

```bash
curl --get http://127.0.0.1:8787/v1/search \
  --header "Authorization: Bearer $XF_SERVE_TOKEN" \
  --data-urlencode "q=release notes" --data "types=dm" --data "context=true"
```

`GET /v1/search` returns the CLI's JSON results. It accepts `q` (required), `types`, `mode`, `sort`, `since`, `until`, `limit` (default 20, maximum 1,000), `offset` (maximum 100,000), `conversation`, `sender`, `participant`, and `context`. Use `replies_only=true` or `no_replies=true` to filter tweets before ranking. `rerank=true` enables the configured reranker. `fast_only=true`, `quality_only=true`, or `blend_factor` from 0 to 1 selects how to combine the two semantic tiers. To return selected fields on a page of matches, pass a comma-separated list such as `fields=id,score`. With `--source`, each result or transcript includes its source archive. Sorting and pagination apply across all configured sources. Each request reads the current archive generation. Use `--port 0` to have the OS assign a port. The server prints its address to stderr.

Use `lang=en,es`, `hashtag=rust,release`, `media=any|photo|video|gif|none`, `retweets_only=true`, or `no_retweets=true` for the same tweet filters as the CLI. Languages and tags accept comma-separated alternatives; different categories combine. These parameters imply tweet-only search and reject incompatible types or message scopes. URL-encode a leading `#` in a hashtag so it is sent as query data rather than a URL fragment:

`reply_to=@alice,id:9007199254740993` and `mention=bob` select exact archived
accounts with the same handle and ID semantics as the CLI. Use URL encoding for
query values, for example `--data-urlencode 'reply_to=@alice'` with `curl`.

```bash
curl --get http://127.0.0.1:8787/v1/search \
  --header "Authorization: Bearer $XF_SERVE_TOKEN" \
  --data-urlencode "q=release" --data "lang=en,es" \
  --data-urlencode "hashtag=#Rust" --data "no_retweets=true" --data "media=video"
```

The server runs up to two searches concurrently by default, so a slow model query can leave another worker available for other clients. Use `--workers N` to choose 1–16 workers. The queue holds at most another `N` searches; further requests receive JSON status `503` with `Retry-After: 1` and can retry after capacity becomes available. Authentication failures, invalid request parameters, and browser preflights are handled immediately even while all search workers are occupied.

Semantic searches reuse locally loaded query models across requests and workers, including optional quality refinement and searches across multiple archives. The server retains at most three local embedding model configurations, evicting idle models when another is needed. It still tries the configured daemon first and reads current archive and vector generations on every request. Search responses and query embeddings are not cached across requests.

The service also reuses current vector indexes. Reuse is tied to the archive, model slot, and published generation; reindexing selects fresh vectors, including when an absent or stale vector file requires loading from SQLite. Concurrent requests share vector initialization. The bounded cache retires obsolete idle generations while preserving snapshots still used by a request.

Reranking also shares local weights across HTTP workers and multi-archive searches. Up to three reranker models remain available, and simultaneous requests for the same model share its initial load. Every request scores its current query and document text independently. The configured daemon is still tried first; unavailable local weights can be installed and picked up by a later request without restarting the server.

For a browser application, allow its exact origin when starting the server. Repeat `--allow-origin` for additional applications:

```bash
xf --db archive.db --index archive.idx serve --port 8787 \
  --allow-origin http://localhost:5173 \
  --allow-origin http://localhost:3000
```

From the allowed application, pass the same bearer token explicitly:

```javascript
async function searchArchive(query, token) {
  const params = new URLSearchParams({ q: query, mode: "lexical" });
  const response = await fetch(`http://127.0.0.1:8787/v1/search?${params}`, {
    credentials: "omit",
    headers: { Authorization: `Bearer ${token}` },
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}
```

Origins must contain only an `http://` or `https://` scheme, hostname, and optional port, with no trailing slash, credentials, path, query, fragment, or wildcard. Hostnames and default ports are normalized; other ports identify distinct origins. Browser access is disabled unless an origin is allowed. Allowed applications can read both results and JSON errors. The server answers their `OPTIONS` preflights without a token for `GET` requests using `Authorization` and, optionally, `Content-Type`; the actual search always requires the token. The same browser settings apply when `serve` combines archives with repeated `--source DATABASE INDEX` options.

## Output Formats

| Format | Description |
|--------|-------------|
| `text` | Human-readable with colors and rich cards/tables (default) |
| `json` | Compact JSON |
| `json-pretty` | Pretty-printed JSON |
| `jsonl` | Newline-delimited JSON records (streaming-friendly) |
| `toon` | Token-Oriented Object Notation (compact LLM/agent format) |
| `csv` | Comma-separated values |
| `compact` | One result per line |

Override default format via `XF_FORMAT`, `XF_OUTPUT_FORMAT`, `TOON_DEFAULT_FORMAT`, or `output.format` in `config.toml`.

## Data Types

| Type | Description |
|------|-------------|
| `tweet` | Your tweets |
| `like` | Tweets you've liked |
| `dm` | Direct messages |
| `grok` | Grok AI conversations |
| `bookmark` | Saved bookmarks (hydrated with local tweet text when available) |
| `follower` | Your followers |
| `following` | Accounts you follow |
| `block` | Blocked accounts |
| `mute` | Muted accounts |

## Storage Locations

By default, `xf` stores data in:

| Platform | Location |
|----------|----------|
| macOS | `~/Library/Application Support/xf/` |
| Linux | `~/.local/share/xf/` |
| Windows | `%LOCALAPPDATA%\xf\` |

Override with environment variables:
- `XF_DB`: Path to SQLite database
- `XF_INDEX`: Path to search index directory

## Data Model

### What Gets Indexed

Each document type has specific fields indexed for search:

#### Tweets

Long-form bodies in `note-tweet.js` and `deleted-note-tweet.js`, including numbered parts, are recovered when a unique creation-time and complete-preview match identifies the original tweet. The restored text is searchable through both keyword indexing and vector chunks while retaining the original tweet ID and metadata. Ambiguous or unmatched notes produce a count-only warning instead of supplying a new body.

Confirmed Notes also contribute unambiguous archived link destinations, including links beyond the status preview. Those destinations appear in URL metadata and the shared input for keyword search, embeddings, and reranking; the restored `full_text` keeps the authored body. Original status URLs are recorded separately, so later conflicting matches or Note revisions can remove derived destinations without losing the status's own links. Reindex an existing archive to recover these Note-only destinations in previously imported tweets. Changes invalidate affected vectors through the normal incremental update path.

Embedded quoted and retweeted posts are retained in `referenced_tweets`, including a quote inside an archived retweet. Their complete archived bodies, link destinations, and attachment descriptions participate in keyword and semantic search. Tweet details and HTML/Markdown reports show the referenced posts separately with their archived authors; JSON and CSV exports retain their structured metadata. The outer post keeps its own `full_text`, ID, date, engagement, and account tweet count. An ID-only reference remains a pointer when its body is absent from the archive. Sparse reimports preserve previously recovered references when their identities agree, while supplied reference revisions update search results and invalidate affected vectors. Reindex an older archive to recover content that previous versions omitted.

| Field | Indexed | Stored | Notes |
|-------|---------|--------|-------|
| `id` | ✅ Term | ✅ | Tweet ID for lookup |
| `full_text` | ✅ Full-text | ✅ | Main search content |
| `created_at` | ✅ Date | ✅ | For date filtering |
| `favorite_count` | ❌ | ✅ | Likes received |
| `retweet_count` | ❌ | ✅ | Retweets received |
| `in_reply_to_status_id` | ✅ Term | ✅ | For thread detection |
| `hashtags` | ❌ | ✅ | Extracted from text |
| `mentions` | ❌ | ✅ | @usernames mentioned |
| `urls` | ✅ Full-text | ✅ | Archived destination URLs alongside the post text |
| `media` | ❌ | ✅ | Media attachments |

#### Likes

| Field | Indexed | Stored | Notes |
|-------|---------|--------|-------|
| `tweet_id` | ✅ Term | ✅ | Liked tweet's ID |
| `full_text` | ✅ Full-text | ✅ | If available in export |
| `expanded_url` | ❌ | ✅ | Link to original |

#### Direct Messages

| Field | Indexed | Stored | Notes |
|-------|---------|--------|-------|
| `id` | ✅ Term | ✅ | Message ID |
| `conversation_id` | ✅ Term | ✅ | For grouping context |
| `text` | ✅ Full-text | ✅ | Message content |
| `sender_id` | ✅ Term | ✅ | Who sent it |
| `recipient_id` | ❌ | ✅ | Who received it |
| `created_at` | ✅ Date | ✅ | Timestamp |
| `urls` | ✅ Full-text | ✅ | Archived destination URLs alongside the message text |

#### Grok Conversations

| Field | Indexed | Stored | Notes |
|-------|---------|--------|-------|
| `chat_id` | ✅ Term | ✅ | Conversation ID |
| `message` | ✅ Full-text | ✅ | Message content |
| `sender` | ✅ Term | ✅ | "user" or "grok" |
| `created_at` | ✅ Date | ✅ | Timestamp |

Grok search IDs preserve the exact chat, timestamp, and sender identity, including
sender names containing underscores or literal percent escapes. Opening an older
database migrates affected vector IDs automatically and preserves their chunks.
Vectors whose old ID referred to multiple messages are retired; their source
messages remain available to keyword search and transcript export. Rebuild stale
keyword indexes with `xf doctor --fix`, and use `xf daemon submit` with the same
model, dimension, and tier options to regenerate retired vectors from the stored
archive. Ordinary `user` and `assistant` IDs stay unchanged.

### Embedding Strategy

All content is stored and keyword-indexed in full. Embeddings preserve the complete searchable text of tweets, likes, DMs, Grok messages, and bookmarks. Documents that exceed a model window use overlapping chunks; shorter documents stay on the batched path without dropping code, Markdown link destinations, or brief replies.

Tweet search also includes the authored descriptions of attached images and videos
when those descriptions are present in the archive. Keyword, semantic, and hybrid
search use the same body and attachment text; search results include the matching
description and attachment metadata. `xf tweet`, record listings, and exports keep
the original archived body.

Tweets and DMs also include the destination URLs recorded in their link metadata.
You can search for a domain or path term even when the original message contains
only a shortened `t.co` link. Keyword search, embeddings, and reranking use the
same expanded destinations, and search results include those URLs. Conversation
transcripts, record listings, and exports preserve the original archived bodies.
All link matching uses the local archive.

Opening an older database upgrades the affected tweet and DM FTS rows automatically
and retires vectors that omitted attachment descriptions or shared destinations.
Unchanged documents keep their vectors. Run `xf doctor --fix` to rebuild a stale
keyword index and reindex the archive to regenerate the affected embeddings.

| Type | Text Source | Notes |
|------|-------------|-------|
| Tweet | `full_text`, authored attachment descriptions, and shared destinations | Full content including long-form tweets, media alt text, and expanded links |
| Like | `full_text` | If available from archive |
| DM | `text` and shared destinations | Full message text and expanded links, including URL-only records |
| Grok | `message` | Full response text |

Whitespace-only non-post documents are skipped. Brief replies such as "OK" and "Thanks" remain eligible for both keyword search and embeddings.

## Security & Privacy

### Your Data Never Leaves Your Machine

`xf` is designed with privacy as a non-negotiable requirement:

```
┌─────────────────────────────────────────────────────────────┐
│                     YOUR MACHINE                            │
│                                                             │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐      │
│  │  X Archive  │───▶│  xf binary  │───▶│  Local DB   │      │
│  │  (input)    │    │  (process)  │    │  (output)   │      │
│  └─────────────┘    └─────────────┘    └─────────────┘      │
│                                                             │
│  ❌ No network calls                                        │
│  ❌ No telemetry                                            │
│  ❌ No cloud sync                                           │
│  ❌ No API keys required                                    │
└─────────────────────────────────────────────────────────────┘
```

### What's Stored Where

| Location | Contents | Sensitive? |
|----------|----------|------------|
| `~/.local/share/xf/xf.db` | Full tweet text, DMs, metadata | ⚠️ **Yes** |
| `~/.local/share/xf/xf_index/` | Tokenized search index | ⚠️ Yes (reversible) |
| Embeddings (in DB) | Numerical vectors | Low (hard to reverse) |

**Recommendations:**

1. **Encrypt your disk**: Use full-disk encryption (FileVault, LUKS, BitLocker)
2. **Secure permissions**: The database is created with user-only permissions (0600)
3. **Backup carefully**: When backing up, treat xf's data directory as sensitive
4. **Delete when done**: `rm -rf ~/.local/share/xf/` removes all indexed data

### No Network Access

xf makes zero network calls during normal search operations:

- **No update checks**: Use `xf update` explicitly when you want to update
- **No telemetry**: No usage stats, no error reporting, no analytics
- **No model downloads by default**: The hash embedder is pure Rust (unless you opt into `xf index --semantic`)
- **No API calls**: Works entirely from your local archive export

The only network access is during:
1. **Installation**: Downloading the binary from GitHub Releases
2. **`xf update`**: Checking for and downloading updates (user-initiated)
3. **Optional semantic indexing**: Downloading the MiniLM model when you run `xf index --semantic`

### Secure Deletion

To completely remove all xf data:

```bash
# Remove database and index
rm -rf ~/.local/share/xf/

# Or on macOS
rm -rf ~/Library/Application\ Support/xf/

# Remove the binary
rm ~/.local/bin/xf
# or
rm /usr/local/bin/xf
```

This permanently deletes all indexed content. The original archive is unaffected.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                       X Data Archive                            │
│   (tweets.js, like.js, direct-messages.js, etc.)                │
└─────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Parser (parser.rs)                           │
│   Handles window.YTD.* JavaScript format with rayon parallelism │
└─────────────────────────────────────────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
┌──────────────────┐ ┌──────────────────┐ ┌──────────────────┐
│ SQLite           │ │ Tantivy          │ │ Vector Index     │
│ (storage.rs)     │ │ (search.rs)      │ │ (vector.rs)      │
│ - Metadata       │ │ - Full-text      │ │ - Embeddings     │
│ - Statistics     │ │ - BM25 ranking   │ │ - SIMD search    │
│ - FTS5 fallback  │ │ - Phrase queries │ │ - F16 storage    │
│ - Tweet lookup   │ │ - Boolean ops    │ │ - Cosine sim     │
└──────────────────┘ └──────────────────┘ └──────────────────┘
        │                   │                   │
        │                   ▼                   │
        │         ┌──────────────────┐          │
        │         │ Hybrid Fusion    │◀─────────┘
        │         │ (hybrid.rs)      │
        │         │ - RRF algorithm  │
        │         │ - Score fusion   │
        │         └────────┬─────────┘
        │                  │
        └────────┬─────────┘
                 ▼
┌─────────────────────────────────────────────────────────────────┐
│                      CLI (cli.rs)                               │
│   clap-based command parsing with rich colored output           │
└─────────────────────────────────────────────────────────────────┘
```

### Processing Pipeline

**Stage 1: Archive Parsing**
- Reads JavaScript files from the archive's `data/` directory
- Strips `window.YTD.<type>.part0 = ` prefix to extract JSON
- Uses `rayon` for parallel parsing of large files

**Stage 2: Storage**
- Normalizes data into structured models (`Tweet`, `Like`, `DirectMessage`, etc.)
- Stores in SQLite with FTS5 virtual tables for fallback search
- Maintains statistics and metadata

**Stage 3: Keyword Indexing**
- Feeds content to Tantivy search engine
- Creates inverted index with BM25 scoring
- Resolves explicit trailing-star prefixes against the full text term dictionary
- Uses bounded edge n-grams for plain autocomplete suggestions

**Stage 4: Embedding Generation**
- Canonicalizes text (strips markdown, normalizes whitespace, filters noise)
- Generates 384-dimensional embeddings via:
  - **Default**: FNV-1a hash embedder (fast, zero external dependencies)
  - **Optional**: MiniLM via FastEmbed when indexed with `--semantic` (true semantic, slower)
- Stores embeddings with F16 quantization (50% size reduction)
- Content hashing (SHA256) enables incremental re-indexing

**Stage 5: Search**
- **Lexical mode**: Tantivy BM25 keyword matching
- **Semantic mode**: Vector similarity via SIMD dot product (hash or ML embeddings)
- **Hybrid mode**: RRF fusion of both result sets for optimal relevance
- Joins with SQLite for full metadata retrieval

### Search Algorithms

`xf` implements three distinct search strategies, each optimized for different use cases:

#### Lexical Search (BM25)

The classic information retrieval approach, powered by [Tantivy](https://github.com/quickwit-oss/tantivy):

- **Algorithm**: BM25 (Best Match 25) with saturation term frequency
- **Strengths**: Exact keyword matching, phrase queries, boolean operators
- **Use case**: When you know the exact words you're looking for

```bash
xf search "async await" --mode lexical
```

#### Semantic Search (Hash or ML Embeddings)

`xf` supports two semantic embedding modes that share the same vector index format:

**A) Default: Hash-Based Vector Similarity**  
Finds content with overlapping vocabulary rather than exact keyword matches:

- **Embedder**: FNV-1a hash-based embeddings (zero external dependencies)
- **Dimensions**: 384-dimensional vectors
- **Similarity**: Cosine similarity via SIMD-accelerated dot product
- **Storage**: F16 quantization reduces memory by 50%

```bash
# Hash-based similarity (default index)
xf search "feeling overwhelmed at work" --mode semantic
```

**How the Hash Embedder Works:**

Unlike neural network embedders (Word2Vec, BERT), xf uses a deterministic hash-based approach:

1. **Tokenize**: Split text on word boundaries
2. **Hash**: FNV-1a 64-bit hash for each token
3. **Project**: Hash determines vector index (`hash % 384`) and sign (MSB)
4. **Normalize**: L2 normalization for cosine similarity

This approach is:
- **Fast**: ~0ms per embedding (no GPU needed)
- **Deterministic**: Same input always produces same output
- **Zero dependencies**: No model files to download

**B) Optional: True Semantic (MiniLM via FastEmbed)**  
When you index with `--semantic`, xf builds MiniLM embeddings for synonym-level matching:

```bash
# Build ML embeddings (downloads ~80MB on first use)
xf index ~/x-archive --semantic

# True semantic similarity
xf search "feeling overwhelmed at work" --mode semantic
```

This mode is:
- **Semantic**: "happy" and "joyful" can match
- **Slower to index**: ~100 items/sec on CPU
- **Larger downloads**: ~80MB model weights on first use

#### Hybrid Search (RRF Fusion)

Combines the best of both approaches using Reciprocal Rank Fusion:

```
                     User Query
                         │
           ┌─────────────┴─────────────┐
           ▼                           ▼
    ┌──────────────┐           ┌──────────────┐
    │   Tantivy    │           │   Vector     │
    │   (BM25)     │           │  (Cosine)    │
    └──────┬───────┘           └──────┬───────┘
           │ Rank 0,1,2...            │ Rank 0,1,2...
           │                          │
           └────────────┬─────────────┘
                        ▼
                ┌───────────────┐
                │  RRF Fusion   │
                │  K=60         │
                └───────┬───────┘
                        ▼
                  Final Results
```

**RRF Algorithm:**

```
Score(doc) = Σ 1/(K + rank + 1)
```

Where:
- **K = 60**: Empirically optimal constant that balances score distribution
- **rank**: 0-indexed position in each result list
- Documents appearing in both lists get scores from both, naturally boosting multi-signal matches

**Why RRF?**

1. **Score normalization**: BM25 scores (0-20+) and cosine similarity (0-1) are incompatible. RRF uses ranks, not scores.
2. **Robust fusion**: Outperforms simple score averaging or max-pooling
3. **No tuning needed**: K=60 works well across diverse datasets
4. **Deterministic**: Tie-breaking by doc ID ensures consistent ordering

```bash
# Default mode—best of both worlds
xf search "productivity tips"
```

### Document Coverage and Query Canonicalization

Long documents of every archive type use overlapping windows of at most 800 Unicode characters, with 20% overlap.
FastEmbed models also tokenize each window without truncation and require it to fit
within 224 tokens (including special tokens), or the model's smaller configured
limit. The original UTF-8 byte offsets and content hashes are stored with each
vector. No part of a long document or code block is discarded.

Semantic search scores each document by its best matching chunk **before** selecting
the top results. Hybrid search then combines one semantic rank per document with
its keyword rank. Results retain the original typed identity and full text, without
duplicates or extra fusion votes for long documents. Changed documents replace
their complete chunk set atomically; unchanged chunk manifests are reused.
Synchronous, two-tier, and daemon indexing use this path.

Short documents use their original searchable text for hashing and batch inference.
Reindex with the same model options to repair embeddings produced by the older
lossy preprocessing pipeline. The pipeline revision forces a source scan; changed
input hashes repair affected records while preserving reusable vectors. Subsequent
unchanged runs reuse the repaired slot. Existing v2 indexes with compatible query
instructions and vector geometry remain searchable during this upgrade.

Queries retain the normalization pipeline:

1. **Unicode NFC**: Normalize composed characters
2. **Strip Markdown**: Remove `**bold**`, `*italic*`, `[links](url)`, headers
3. **Collapse Code Blocks**: Keep first 20 + last 10 lines of code
4. **Normalize Whitespace**: Collapse runs of spaces/newlines
5. **Filter Low-Signal**: Skip trivial content ("OK", "Thanks", "Done")
6. **Truncate**: Cap at 2000 characters before model tokenization

This normalizes query phrasing without changing the archived document inputs.

### Model Input Conventions and Upgrades

[E5](https://huggingface.co/intfloat/multilingual-e5-small) retrieval uses `query: `
for searches and `passage: ` for archived documents.
[Nomic v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) uses
`search_query: ` and `search_document: `. xf supplies these
instructions in local and daemon inference and counts their tokens when splitting
documents. Stored archive text and chunk byte offsets retain the original content.
Nomic vectors are centered and normalized at their native dimension before any
MRL projection; reduced vectors are normalized again after projection.

When upgrading from versions that generated unprefixed or truncated embeddings,
rerun your existing `xf index` command with the same model, dimensions, and tier
options. Affected vectors are regenerated and published atomically, then reused on
later imports; `--force` is unnecessary. Search detects older E5, Nomic, and Static
MRL index generations and requests this rebuild before using their vectors. If a
daemon is running, stop it with
`xf daemon stop` **before replacing the older binary**, then start the updated
daemon with `xf daemon start`. An older daemon reports a protocol-version mismatch
to the updated client until it is restarted.

## Real-World Recipes

Here are practical examples for common tasks:

### Finding That Tweet You Vaguely Remember

```bash
# You remember talking about "that one coffee shop in Brooklyn"
xf search "coffee brooklyn" --mode hybrid

# You remember the vibe but not the words
xf search "cozy morning routine" --mode semantic

# Combine with date if you remember roughly when
xf search "vacation" --since "2023-06" --until "2023-09"
```

### Analyzing Your Posting Patterns

```bash
# Most engaged tweets (by likes + retweets)
xf search "" --types tweet --sort engagement --limit 20

# Your tweets from a specific era
xf search "" --since "2020-03" --until "2020-06" --types tweet

# Detailed stats about your archive
xf stats --detailed
```

### Exporting Data for Analysis

```bash
# Export all tweets as JSON for external processing
xf search "" --types tweet --limit 100000 --format json > all_tweets.json

# Export to CSV for spreadsheets
xf search "project" --format csv > project_tweets.csv

# Get tweets as JSONL (one per line) for streaming processing
xf search "" --types tweet --format json | jq -c '.[]' > tweets.jsonl
```

### Searching DM Conversations

```bash
# Find DMs about a topic with full conversation context
xf search "dinner plans" --types dm --context

# Export a specific conversation thread
xf search "project update" --types dm --context --format json > project_thread.json
```

### Scripting and Automation

```bash
# Count tweets containing "rust" by year
xf search "rust" --format json --limit 10000 | \
  jq -r '.[].created_at[:4]' | sort | uniq -c

# Find all unique hashtags you've used
xf search "" --types tweet --format json --limit 100000 | \
  jq -r '.[].text' | grep -oE '#\w+' | sort | uniq -c | sort -rn | head -20

# Daily tweet count (requires jq)
xf search "" --types tweet --format json --limit 100000 | \
  jq -r '.[].created_at[:10]' | sort | uniq -c

# Backup your indexed data
tar -czvf xf-backup.tar.gz ~/.local/share/xf/
```

### Shell Integration

```bash
# Add to your shell aliases (~/.bashrc or ~/.zshrc)
alias xs='xf search'
alias xst='xf search --types tweet'
alias xsd='xf search --types dm --context'
alias xsl='xf search --types like'

# Function to search and copy first result
xfirst() {
  xf search "$@" --limit 1 --format json | jq -r '.[0].text'
}

# Quick stats check
alias xinfo='xf stats --format json | jq'
```

## Technical Deep Dives

### Why BM25 Over TF-IDF?

Traditional TF-IDF (Term Frequency–Inverse Document Frequency) has a flaw: term frequency grows linearly forever. A document mentioning "rust" 100 times scores 10x higher than one mentioning it 10 times—but is it really 10x more relevant?

BM25 adds **saturation**: after a point, additional occurrences contribute diminishing returns.

```
BM25 score = IDF × (tf × (k₁ + 1)) / (tf + k₁ × (1 - b + b × (docLen/avgDocLen)))
```

Where:
- **k₁ = 1.2**: Controls term frequency saturation
- **b = 0.75**: Controls document length normalization

This means:
- Short tweets aren't penalized for being short
- Repetitive content doesn't dominate results
- Relevance better matches human intuition

### Why FNV-1a for Hashing?

The embedder uses FNV-1a (Fowler–Noll–Vo) rather than cryptographic hashes:

| Property | FNV-1a | SHA256 | MurmurHash3 |
|----------|--------|--------|-------------|
| Speed | ⚡ Fastest | 🐢 Slow | ⚡ Fast |
| Distribution | Good | Excellent | Excellent |
| Deterministic | ✅ Yes | ✅ Yes | ⚠️ Seed-dependent |
| Simplicity | ✅ ~10 lines | ❌ Complex | ⚠️ Medium |

FNV-1a's key advantage: **simplicity with good distribution**. For embedding purposes, we need consistent hashing that spreads tokens across dimensions—not cryptographic security.

```rust
// FNV-1a in ~5 lines
const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(FNV_OFFSET, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME)
    })
}
```

### Why 384 Dimensions?

The embedding dimension (384) is chosen to match common ML embedders:

- **MiniLM-L6**: 384 dimensions
- **all-MiniLM-L6-v2**: 384 dimensions
- **paraphrase-MiniLM-L6-v2**: 384 dimensions

This means if you later want to swap in a neural embedder, the vector index structure remains compatible. It's also a sweet spot:
- **Large enough**: Good representation capacity
- **Small enough**: Fast dot products, reasonable storage
- **Power of 2 adjacent**: 384 = 256 + 128, good for SIMD alignment

### F16 Quantization Trade-offs

Embeddings are stored as 16-bit floats (F16) rather than 32-bit (F32):

| Format | Size per Vector | Precision | Speed Impact |
|--------|-----------------|-----------|--------------|
| F32 | 1,536 bytes | Full | Baseline |
| F16 | 768 bytes | ~3 decimal places | ~Same |
| INT8 | 384 bytes | ~2 decimal places | Faster |

Why F16?
- **50% storage reduction**: 768 bytes vs 1,536 bytes per embedding
- **Negligible precision loss**: Cosine similarity differences < 0.001
- **Fast conversion**: Hardware F16↔F32 conversion on modern CPUs
- **Good enough**: Personal archives don't need INT8's extra compression

### SIMD Dot Product Optimization

Vector similarity uses SIMD (Single Instruction, Multiple Data) for parallel computation:

```rust
use wide::f32x8;

pub fn dot_product_simd(a: &[f32], b: &[f32]) -> f32 {
    let chunks = a.len() / 8;
    let mut sum = f32x8::ZERO;

    for i in 0..chunks {
        let va = f32x8::from(&a[i*8..][..8]);
        let vb = f32x8::from(&b[i*8..][..8]);
        sum += va * vb;
    }

    // Horizontal sum + handle remainder
    sum.reduce_add() + a[chunks*8..].iter()
        .zip(&b[chunks*8..])
        .map(|(x, y)| x * y)
        .sum::<f32>()
}
```

This processes 8 floats per instruction, achieving:
- **~8x throughput** on supported CPUs
- **Portable**: Uses `wide` crate for cross-platform SIMD
- **Fallback**: Scalar loop for non-aligned remainders

### SQLite Performance Tuning

The database uses aggressive performance settings:

```sql
PRAGMA journal_mode = WAL;      -- Write-Ahead Logging: concurrent reads
PRAGMA synchronous = NORMAL;    -- Balanced durability vs speed
PRAGMA foreign_keys = ON;       -- Referential integrity
PRAGMA cache_size = -64000;     -- 64MB page cache
PRAGMA temp_store = MEMORY;     -- Temp tables in RAM
```

**Why WAL mode?**
- Readers don't block writers
- Writers don't block readers
- Better performance for read-heavy workloads (search is read-heavy)

**Why -64000 cache?**
- Negative values = KB (so -64000 = 64MB)
- Keeps hot pages in memory
- Reduces disk I/O for repeated queries

## Performance

`xf` is designed for speed:

- **Indexing (hash)**: ~10,000 documents/second
- **Indexing (semantic ML)**: ~100 documents/second (CPU, model-dependent)
- **Search**: Sub-millisecond for most lexical queries; semantic adds embedding cost
- **Memory**: Efficient memory-mapped index files
- **Parallelism**: Multi-threaded parsing via rayon

### Benchmarks

On a typical archive (12,000 tweets, 40,000 likes):

| Operation | Time |
|-----------|------|
| Index + embed (hash) | ~8 seconds |
| Index + embed (semantic ML) | ~100 items/sec (CPU, model-dependent) |
| Lexical search | <1ms |
| Semantic search (hash) | <5ms |
| Semantic search (ML) | higher latency (embedding cost; model-dependent) |
| Hybrid search | <10ms (hash), higher with ML |

| Storage | Size |
|---------|------|
| SQLite database | ~10MB |
| Tantivy index | ~15MB |
| Embeddings (F16) | ~3MB |

### Performance Optimizations

**1. Lazy Static Initialization**
- Regex patterns and search readers are compiled once on first use
- Subsequent operations reuse compiled resources

**2. Parallel Parsing**
- Uses `rayon` to parse archive files in parallel
- Takes full advantage of multi-core CPUs
- Automatically scales to available cores

**3. Memory-Mapped Index**
- Tantivy uses memory-mapped files for the search index
- OS manages caching automatically
- Subsequent searches benefit from warm cache

**4. SIMD Vector Operations**
- Dot products use `wide` crate for 8-float SIMD operations
- 8x theoretical throughput improvement
- Portable across x86_64 and ARM64

**5. F16 Quantization**
- Embeddings stored as 16-bit floats
- 50% memory reduction with negligible precision loss
- Fast hardware conversion on modern CPUs

**6. Content Hashing for Dedup**
- SHA256 hash of complete model-prepared document input
- Skip re-embedding unchanged content on re-index
- Incremental updates are fast

**7. Release Profile**

```toml
[profile.release]
opt-level = "z"     # Optimize for size (lean binary)
lto = true          # Link-time optimization across crates
codegen-units = 1   # Single codegen unit for better optimization
panic = "abort"     # Smaller binary, no unwinding overhead
strip = true        # Remove debug symbols
```

### Scaling Characteristics

| Archive Size | Index Time | Search Time | Memory (Runtime) |
|--------------|------------|-------------|------------------|
| 1K docs | ~1s | <1ms | ~10MB |
| 10K docs | ~3s | <1ms | ~20MB |
| 50K docs | ~10s | <5ms | ~50MB |
| 100K docs | ~20s | <10ms | ~100MB |

*Tested on M2 MacBook Pro. Times vary by CPU and disk speed.*

## Building from Source

Requirements:
- Rust nightly (automatically selected via `rust-toolchain.toml`)
- Git

```bash
git clone https://github.com/Dicklesworthstone/xf.git
cd xf
cargo build --release
```

### Running Tests

```bash
cargo test
```

### Running Benchmarks

```bash
cargo bench
```

### Performance Corpus & Golden Outputs

`xf` includes a deterministic performance corpus under `tests/fixtures/perf_corpus/`.
To regenerate it locally:

```bash
python3 scripts/generate_perf_corpus.py --seed 42 --output-dir tests/fixtures/perf_corpus
```

Golden outputs for isomorphism checks live in `tests/fixtures/golden_outputs/` and can
be refreshed with:

```bash
./scripts/verify_isomorphism.sh --update
```

## Troubleshooting

### "No archive indexed yet"

You need to run `xf index` before searching:

```bash
xf index ~/path/to/your/x-archive
```

The archive should contain a `data/` directory with files like `tweets.js`.

### "Search index missing"

The Tantivy index got corrupted or deleted. Rebuild it:

```bash
xf index ~/path/to/your/x-archive --force
```

### Slow first search after restart

This is normal. The first search loads the index into memory (~100-500ms). Subsequent searches are <10ms. The OS caches the memory-mapped files.

### No results for a query I know should match

Try different search modes:

```bash
# If lexical finds nothing, try semantic
xf search "that thing about coffee" --mode semantic

# Check if the content type is indexed
xf stats  # Shows counts by type

# Try broader terms
xf search "coffee" --mode lexical
```

### "Failed to parse archive"

The archive might be incomplete or from an unexpected format. Check:

```bash
# Verify the archive structure
ls ~/x-archive/data/

# Should see: tweets.js, like.js, direct-messages.js, etc.

# Try the doctor command
xf doctor --archive ~/x-archive
```

### High memory usage

For very large archives (100K+ documents), memory usage during indexing can spike. After indexing completes, runtime memory is minimal since indices are memory-mapped.

If indexing runs out of memory:
1. Close other applications
2. Consider indexing specific types: `xf index ~/archive --only tweet,like`
3. The embedding generation is the most memory-intensive phase

### Embeddings missing (semantic search returns nothing)

Re-index to generate embeddings:

```bash
xf index ~/x-archive --force
```

Check embedding count:
```bash
xf stats --format json | jq '.embeddings'
```

## Limitations

### What xf Doesn't Do

- **Real-time sync**: xf works on static archive exports, not live data
- **Media search**: Can't search image/video content (only text metadata)
- **True synonyms (hash mode)**: Hash embedder finds related words, not true synonyms ("car" won't find "automobile" unless they co-occur in your tweets). Use `xf index --semantic` to enable ML embeddings.
- **Archive scans**: Incremental indexing still reads and validates the selected input files. X exports do not supply a reliable list of changed records.

### Known Limitations of the Hash Embedder

The hash-based embedder is fast and dependency-free, but has limitations compared to neural embedders (MiniLM is available via `xf index --semantic`):

| Capability | Hash Embedder | Neural (BERT/MiniLM) |
|------------|---------------|----------------------|
| Word co-occurrence | ✅ Yes | ✅ Yes |
| Synonyms | ❌ No | ✅ Yes |
| Typo tolerance | ❌ No | ⚠️ Sometimes |
| Context understanding | ❌ No | ✅ Yes |
| Sentence meaning | ⚠️ Bag-of-words | ✅ Full context |
| Speed | ✅ ~0ms | 🐢 ~10-100ms |
| Dependencies | ✅ None | ❌ Model files |

**When this matters**: If you search "automobile" hoping to find tweets about "cars", the hash embedder won't help. Use lexical search with explicit synonyms: `xf search "car OR automobile OR vehicle"`.

**When it doesn't matter**: For personal archives, you typically remember some of the words you used. Hash-based similarity helps when your query shares vocabulary with the target text (e.g., "stressed deadlines" matches "deadline stress").

### Archive Format Dependencies

xf expects the standard X data export format:
- `data/` directory structure
- `window.YTD.*` JavaScript prefix
- JSON arrays of tweet/DM/like objects

If X changes their export format significantly, xf may need updates to parse it correctly.

## FAQ

### Why "xf"?

`xf` stands for "x_find" - a fast way to find things in your X (formerly Twitter) data.

### Is my data safe?

Yes! All data stays on your local machine. `xf` never sends data anywhere. The search index and database are stored locally.

### Can I search old tweets?

Yes. `xf` also reads posts from the separate `twitter-circle-tweet.js` collection and its numbered parts. Search, view, and export these using the `tweet` type.

### What about deleted tweets?

`xf` indexes deleted posts when their text is present in `deleted-tweets.js`,
`deleted-tweet.js`, or their numbered `-partN.js` files. They use the same tweet
search, export, and embedding paths as timeline and Community posts. If a live
and deleted copy share an ID in one export, the live copy takes precedence.
Header-only deletion records contain no post text and are not indexed.

### How do I update?

```bash
curl -fsSL "https://raw.githubusercontent.com/Dicklesworthstone/xf/main/install.sh?$(date +%s)" | bash
```

Or use the built-in command:

```bash
xf update
```

### The search is slow. What's wrong?

First search after restart may be slower as the index loads. Subsequent searches should be sub-millisecond. If consistently slow, try rebuilding the index with `xf index --force`.

### Can I search multiple archives?

Keep a database and index directory for each account. Pass each pair to `xf search-all` to search them together.

```bash
xf --db personal.db --index personal.idx index ~/archives/personal
xf --db work.db --index work.idx index ~/archives/work
xf search-all "release notes" --source personal.db personal.idx --source work.db work.idx
xf search-all "release notes" --source personal.db personal.idx --source work.db work.idx --types dm --sort date-desc --limit 10 --format json
```

The command searches the explicitly listed archives using the same lexical, semantic, hybrid, and two-tier modes as `xf search`. Relevance interleaves each account's first match, then its second, in the source order you supplied. Date and engagement sorting apply across all accounts. `--offset` and `--limit` select a single global page. Each structured hit includes a `source` object with its database path and recorded account identity, including when you use `--fields`. With `--context`, conversations and match highlights stay tied to their originating account.

### What query syntax is supported?

Tantivy's query parser supports:
- Terms: `word`
- Phrases: `"multiple words"`
- Boolean: `term1 AND term2`, `term1 OR term2`
- Exclusion: `term1 NOT term2`
- Wildcards: `rust*`
- Field-specific: `type:tweet text:rust`

### When should I use semantic vs lexical search?

**Use lexical (`--mode lexical`) when:**
- You know the exact words or phrases
- You need boolean operators (`AND`, `OR`, `NOT`)
- You're searching for specific names, hashtags, or technical terms

**Use semantic (`--mode semantic`) when:**
- You want vector similarity instead of exact keyword matching
- **Default (hash)**: broader recall based on word overlap
- **With `xf index --semantic`**: synonym-level matching (true semantic)

**Use hybrid (default) when:**
- You're not sure which approach is best
- You want the most comprehensive results
- Hybrid combines both and uses RRF to rank results optimally

### How does semantic search work?

`xf` supports two embedding modes:

**Default (hash-based):** no model downloads. Each word is hashed (FNV-1a) to deterministically select which dimensions to activate in a 384-dimensional vector. This approach:

- Requires **no model download** (zero bytes of ML weights)
- Runs in **~0ms** (no GPU needed)
- Produces **deterministic** results (same input = same output)
- Works well for **word overlap** and **topic similarity**

Tradeoff: it won't understand pure synonyms (e.g., "car" vs "automobile").

**Optional (ML-based):** run `xf index --semantic` to build MiniLM embeddings. This enables true semantic matching but is slower to index and requires a one-time model download (~80MB).

### Why is hybrid search the default?

Hybrid search gives you the best of both worlds:

1. **Lexical catches exact matches** — important for names, hashtags, URLs
2. **Semantic catches related content** — via vector similarity (hash by default, ML when indexed with `--semantic`)
3. **RRF fusion prioritizes documents that score well in both** — naturally surfacing the most relevant results

If a document ranks #1 in both lexical and semantic results, it's almost certainly what you're looking for.

### Does semantic search require re-indexing?

Yes. Embeddings are generated automatically during `xf index`, but the **embedder choice is fixed at index time**:

- Default: hash embeddings
- Optional: ML embeddings via `xf index --semantic`

If you switch between hash and ML, re-run indexing so the vector index matches the embedder. Use:

```bash
xf index ~/x-archive --force            # rebuild with hash embeddings
xf index ~/x-archive --semantic --force # rebuild with ML embeddings
```

## Contributing

*About Contributions:* Please don't take this the wrong way, but I do not accept outside contributions for any of my projects. I simply don't have the mental bandwidth to review anything, and it's my name on the thing, so I'm responsible for any problems it causes; thus, the risk-reward is highly asymmetric from my perspective. I'd also have to worry about other "stakeholders," which seems unwise for tools I mostly make for myself for free. Feel free to submit issues, and even PRs if you want to illustrate a proposed fix, but know I won't merge them directly. Instead, I'll have Claude or Codex review submissions via `gh` and independently decide whether and how to address them. Bug reports in particular are welcome. Sorry if this offends, but I want to avoid wasted time and hurt feelings. I understand this isn't in sync with the prevailing open-source ethos that seeks community contributions, but it's the only way I can move at this velocity and keep my sanity.

## License

MIT License (with OpenAI/Anthropic Rider) — see [LICENSE](LICENSE) for details.

---

Built with Rust, Tantivy, and SQLite. Features hybrid search combining keyword matching with semantic similarity via RRF fusion. Inspired by the need to actually search through years of tweets.
