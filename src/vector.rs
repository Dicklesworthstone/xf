//! Vector search for semantic similarity.
//!
//! Provides in-memory vector search with SIMD-accelerated dot product.
//! Vectors are loaded from `SQLite` at startup and searched using cosine
//! similarity (which equals dot product for L2-normalized vectors).

use crate::embedder::dot_product_simd;
use crate::storage::Storage;
use anyhow::{Context, Result, ensure};
use fmmap::{MmapFile, MmapFileExt};
use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::str;
use std::sync::Arc;

const VECTOR_INDEX_MAGIC: [u8; 4] = *b"XFVI";
const VECTOR_INDEX_VERSION: u16 = 2;
const VECTOR_INDEX_HEADER_LEN: usize = 64;
const VECTOR_INDEX_DOC_TYPE_ENCODING: u8 = 0;

fn embedding_generation_tag(storage: &Storage, model_id: &str) -> Result<[u8; 32]> {
    let mut tag = [0; 32];
    if let Some(generation) = storage.get_embedding_generation(model_id)? {
        ensure!(
            generation.len() == tag.len()
                && generation.as_bytes().iter().all(u8::is_ascii_hexdigit),
            "invalid embedding generation for slot '{model_id}'"
        );
        tag.copy_from_slice(generation.as_bytes());
    }
    Ok(tag)
}

#[derive(Debug, Clone, Copy)]
struct VectorIndexHeader {
    version: u16,
    doc_type_encoding: u8,
    dimension: u32,
    record_count: u64,
    offsets_start: u64,
    generation: [u8; 32],
}

fn parse_vector_index_header(bytes: &[u8]) -> Result<VectorIndexHeader> {
    ensure!(
        bytes.len() >= VECTOR_INDEX_HEADER_LEN,
        "vector index header truncated"
    );
    ensure!(
        bytes[0..4] == VECTOR_INDEX_MAGIC,
        "vector index magic mismatch"
    );

    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    let doc_type_encoding = bytes[6];
    let dimension = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let record_count = u64::from_le_bytes([
        bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17], bytes[18], bytes[19],
    ]);
    let offsets_start = u64::from_le_bytes([
        bytes[20], bytes[21], bytes[22], bytes[23], bytes[24], bytes[25], bytes[26], bytes[27],
    ]);
    let mut generation = [0; 32];
    generation.copy_from_slice(&bytes[32..64]);

    Ok(VectorIndexHeader {
        version,
        doc_type_encoding,
        dimension,
        record_count,
        offsets_start,
        generation,
    })
}

/// Encode `doc_type` string to u8 for compact storage.
/// Returns None for unknown types.
fn encode_doc_type(doc_type: &str) -> Option<u8> {
    match doc_type {
        "tweet" => Some(0),
        "like" => Some(1),
        "dm" => Some(2),
        "grok" => Some(3),
        "bookmark" => Some(4),
        _ => None,
    }
}

/// Decode `doc_type` u8 to string.
const fn decode_doc_type(value: u8) -> Option<&'static str> {
    match value {
        0 => Some("tweet"),
        1 => Some("like"),
        2 => Some("dm"),
        3 => Some("grok"),
        4 => Some("bookmark"),
        _ => None,
    }
}

/// Intern a `doc_type` string to a static reference.
///
/// Returns `&'static str` for known types, avoiding allocations.
/// Unknown types default to "tweet".
fn intern_doc_type(doc_type: &str) -> &'static str {
    match doc_type {
        "like" => "like",
        "dm" => "dm",
        "grok" => "grok",
        "bookmark" => "bookmark",
        _ => "tweet", // Default for unknown types (including "tweet")
    }
}

fn validate_doc_type(value: u8) -> Result<()> {
    ensure!(value <= 4, "invalid doc_type encoding");
    Ok(())
}

fn validate_vector_index_layout(bytes: &[u8]) -> Result<()> {
    let header = parse_vector_index_header(bytes)?;

    ensure!(
        header.version == VECTOR_INDEX_VERSION,
        "unsupported vector index version"
    );
    ensure!(
        header.doc_type_encoding == VECTOR_INDEX_DOC_TYPE_ENCODING,
        "unsupported doc_type encoding"
    );
    ensure!(header.dimension > 0, "embedding dimension must be non-zero");
    ensure!(
        header.generation == [0; 32] || header.generation.iter().all(u8::is_ascii_hexdigit),
        "invalid vector index generation"
    );
    let offsets_start = usize::try_from(header.offsets_start)
        .map_err(|_| anyhow::anyhow!("offsets start overflow"))?;
    ensure!(
        offsets_start >= VECTOR_INDEX_HEADER_LEN,
        "offsets start precedes header"
    );

    let offsets_bytes = header
        .record_count
        .checked_mul(8)
        .ok_or_else(|| anyhow::anyhow!("offset table size overflow"))?;
    let offsets_end = header
        .offsets_start
        .checked_add(offsets_bytes)
        .ok_or_else(|| anyhow::anyhow!("offset table end overflow"))?;
    let offsets_end =
        usize::try_from(offsets_end).map_err(|_| anyhow::anyhow!("offset table end overflow"))?;
    ensure!(
        offsets_end <= bytes.len(),
        "offset table exceeds file length"
    );

    let offsets_slice = &bytes[offsets_start..offsets_end];
    let record_base = offsets_end;
    let embedding_len = header.dimension as usize * 2;

    let mut last_offset = None;
    for chunk in offsets_slice.chunks_exact(8) {
        let offset = usize::try_from(u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]))
        .map_err(|_| anyhow::anyhow!("record offset overflow"))?;

        ensure!(offset >= record_base, "record offset precedes data section");
        ensure!(offset < bytes.len(), "record offset out of bounds");
        if let Some(prev) = last_offset {
            ensure!(offset >= prev, "record offsets not sorted");
        }
        last_offset = Some(offset);

        let record = &bytes[offset..];
        ensure!(record.len() >= 4, "record truncated");
        let doc_type = record[0];
        validate_doc_type(doc_type)?;
        let doc_id_len = u16::from_le_bytes([record[2], record[3]]) as usize;
        ensure!(doc_id_len > 0, "doc_id length must be non-zero");

        let header_len = 4usize;
        let total_len = header_len
            .checked_add(doc_id_len)
            .and_then(|v| v.checked_add(embedding_len))
            .ok_or_else(|| anyhow::anyhow!("record length overflow"))?;
        ensure!(record.len() >= total_len, "record length exceeds file");

        let doc_id_bytes = &record[header_len..header_len + doc_id_len];
        str::from_utf8(doc_id_bytes).map_err(|_| anyhow::anyhow!("doc_id is not valid UTF-8"))?;
    }

    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct DocTypeFilter {
    allowed: [bool; 5],
}

impl DocTypeFilter {
    fn from_types(doc_types: &[&str]) -> Self {
        let mut allowed = [false; 5];
        for doc_type in doc_types {
            if let Some(code) = encode_doc_type(doc_type) {
                let idx = usize::from(code);
                if idx < allowed.len() {
                    allowed[idx] = true;
                }
            }
        }
        Self { allowed }
    }

    fn new(doc_types: Option<&[&str]>) -> Option<Self> {
        doc_types.map(Self::from_types)
    }

    #[inline]
    fn is_empty(self) -> bool {
        !self.allowed.iter().any(|&b| b)
    }

    #[inline]
    fn allows(self, code: u8) -> bool {
        let idx = usize::from(code);
        self.allowed.get(idx).copied().unwrap_or(false)
    }

    #[inline]
    fn allows_str(self, doc_type: &str) -> bool {
        encode_doc_type(doc_type).is_some_and(|code| self.allows(code))
    }
}

#[inline]
fn dot_product_f16_simd(query: &[f32], embedding: &[u8]) -> Option<f32> {
    use half::f16;
    use wide::f32x8;

    if embedding.len() != query.len().saturating_mul(2) {
        return None;
    }
    if query.is_empty() {
        return Some(0.0);
    }

    let q_chunks = query.chunks_exact(8);
    let e_chunks = embedding.chunks_exact(16);
    let q_rem = q_chunks.remainder();
    let e_rem = e_chunks.remainder();

    let mut sum = f32x8::ZERO;
    for (qc, ec) in q_chunks.zip(e_chunks) {
        let q_vec = f32x8::new([qc[0], qc[1], qc[2], qc[3], qc[4], qc[5], qc[6], qc[7]]);
        let e_vec = f32x8::new([
            f16::from_le_bytes([ec[0], ec[1]]).to_f32(),
            f16::from_le_bytes([ec[2], ec[3]]).to_f32(),
            f16::from_le_bytes([ec[4], ec[5]]).to_f32(),
            f16::from_le_bytes([ec[6], ec[7]]).to_f32(),
            f16::from_le_bytes([ec[8], ec[9]]).to_f32(),
            f16::from_le_bytes([ec[10], ec[11]]).to_f32(),
            f16::from_le_bytes([ec[12], ec[13]]).to_f32(),
            f16::from_le_bytes([ec[14], ec[15]]).to_f32(),
        ]);
        sum += q_vec * e_vec;
    }

    let mut scalar_sum: f32 = sum.reduce_add();
    for (&q, ec) in q_rem.iter().zip(e_rem.chunks_exact(2)) {
        scalar_sum = q.mul_add(f16::from_le_bytes([ec[0], ec[1]]).to_f32(), scalar_sum);
    }

    Some(scalar_sum)
}

/// Default filename for the vector index file.
pub const VECTOR_INDEX_FILENAME: &str = "vector.idx";
/// Filename for the fast-tier vector index (two-tier search).
pub const VECTOR_INDEX_FAST_FILENAME: &str = "vector.fast.idx";
/// Filename for the quality-tier vector index (two-tier search).
pub const VECTOR_INDEX_QUALITY_FILENAME: &str = "vector.quality.idx";

/// Return the canonical filename for one supported embedding storage slot.
///
/// A filename always belongs to the same slot, independently of which slot
/// is currently selected for primary search.
///
/// # Errors
///
/// Returns an error for unsupported model slots.
pub fn vector_index_filename(model_id: &str) -> Result<&'static str> {
    match model_id {
        "default" => Ok(VECTOR_INDEX_FILENAME),
        "fast" => Ok(VECTOR_INDEX_FAST_FILENAME),
        "quality" => Ok(VECTOR_INDEX_QUALITY_FILENAME),
        _ => anyhow::bail!(
            "unsupported embedding model slot '{model_id}'; expected default, fast, or quality"
        ),
    }
}

/// Inspect a reusable canonical cache during indexing. Treat missing, stale,
/// and unreadable files as cache misses so a new write can repair them.
#[must_use]
pub fn current_vector_index_stats(
    index_path: &std::path::Path,
    storage: &Storage,
    model_id: &str,
) -> Option<WriteVectorIndexStats> {
    use std::io::Read;

    let filename = vector_index_filename(model_id).ok()?;
    let path = index_path.join(filename);
    let metadata = path.symlink_metadata().ok()?;
    if !metadata.is_file() {
        return None;
    }
    // Most fresh builds replace a stale file. Discard it from its header
    // before walking offsets or counting vectors.
    let mut bytes = [0; VECTOR_INDEX_HEADER_LEN];
    std::fs::File::open(path).ok()?.read_exact(&mut bytes).ok()?;
    let header = parse_vector_index_header(&bytes).ok()?;
    if header.generation != embedding_generation_tag(storage, model_id).ok()? {
        return None;
    }
    let index = VectorIndex::load_current_named(index_path, storage, filename, model_id).ok()??;
    if storage.sample_embedding(model_id).ok()??.len() != index.dimension() {
        return None;
    }
    Some(WriteVectorIndexStats {
        record_count: index.len(),
        file_size: metadata.len(),
    })
}

/// Write the selected primary vector index from one embedding storage slot.
///
/// This creates a compact binary file that can be memory-mapped for fast
/// semantic search without scanning `SQLite`.
///
/// # Arguments
///
/// * `index_path` - Directory where the slot's canonical file will be written.
/// * `storage` - Storage instance containing the primary slot selection.
///
/// # File Format
///
/// The file has the following structure:
/// - Header (64 bytes): magic, version, dimension, record count, offsets pointer,
///   and the generation of the embedding slot
/// - Offset table: array of u64 offsets to each record
/// - Records: `doc_type` (u8), reserved (u8), `doc_id_len` (u16), `doc_id`, embedding (F16)
///
/// Records are sorted by (`doc_type`, `doc_id`) for deterministic ordering.
///
/// # Errors
///
/// Returns an error if loading embeddings fails or if file I/O fails.
pub fn write_vector_index(
    index_path: &std::path::Path,
    storage: &Storage,
) -> Result<WriteVectorIndexStats> {
    let model_id = storage.primary_embedding_model_id()?;
    write_primary_vector_index(index_path, storage, &model_id)
}

/// Publish a slot's canonical vector file and select it for primary search.
///
/// The primary pointer is updated only after a successful write. An empty
/// slot is still selected; readers ignore any old cache file for an empty slot.
///
/// # Errors
///
/// Returns an error for unsupported slots, failed writes, or failed metadata updates.
pub fn write_primary_vector_index(
    index_path: &std::path::Path,
    storage: &Storage,
    model_id: &str,
) -> Result<WriteVectorIndexStats> {
    let filename = vector_index_filename(model_id)?;
    let stats = write_vector_index_named(index_path, storage, filename, Some(model_id))?;
    storage.set_primary_embedding_model_id(model_id)?;
    Ok(stats)
}

/// Write a named vector index file from embeddings filtered by model ID.
///
/// `None` selects the primary slot; it never combines different model slots.
/// Canonical filenames must match their slot. An explicit slot may also be
/// written to a custom filename without changing the primary selection.
///
/// # Errors
///
/// Returns an error if loading embeddings fails or if file I/O fails.
pub fn write_vector_index_named(
    index_path: &std::path::Path,
    storage: &Storage,
    filename: &str,
    model_id_filter: Option<&str>,
) -> Result<WriteVectorIndexStats> {
    use std::io::{BufWriter, Seek, SeekFrom, Write};

    ensure!(
        std::path::Path::new(filename)
            .file_name()
            .and_then(|name| name.to_str())
            == Some(filename),
        "vector index filename must be a plain filename: '{filename}'"
    );
    let model_id = match model_id_filter {
        Some(model_id) => model_id.to_string(),
        None => storage.primary_embedding_model_id()?,
    };
    let canonical_model = match filename {
        VECTOR_INDEX_FILENAME => Some("default"),
        VECTOR_INDEX_FAST_FILENAME => Some("fast"),
        VECTOR_INDEX_QUALITY_FILENAME => Some("quality"),
        _ => None,
    };
    if let Some(expected_model) = canonical_model {
        ensure!(
            model_id == expected_model,
            "vector filename '{filename}' belongs to slot '{expected_model}', not '{model_id}'"
        );
    }

    storage.ensure_embedding_generation(&model_id)?;
    let snapshot = storage.connection().unchecked_transaction()?;
    let generation = embedding_generation_tag(storage, &model_id)?;
    let record_count = u64::try_from(storage.embedding_count_for_model(&model_id)?)?;
    if record_count == 0 {
        return Ok(WriteVectorIndexStats {
            record_count: 0,
            file_size: 0,
        });
    }
    let embedding_bytes = usize::try_from(snapshot.query_row(
        "SELECT length(embedding) FROM embeddings WHERE model_id = ? LIMIT 1",
        [&model_id],
        |row| row.get::<_, i64>(0),
    )?)?;
    ensure!(
        embedding_bytes > 0 && embedding_bytes % 2 == 0,
        "invalid embedding byte length: {embedding_bytes}"
    );
    let dimension = u32::try_from(embedding_bytes / 2)?;
    let offsets_start = VECTOR_INDEX_HEADER_LEN as u64;
    let records_start = record_count
        .checked_mul(8)
        .and_then(|len| offsets_start.checked_add(len))
        .ok_or_else(|| anyhow::anyhow!("vector index offset table exceeds maximum size"))?;

    let file = tempfile::Builder::new()
        .prefix(&format!(".{filename}."))
        .suffix(".tmp")
        .tempfile_in(index_path)?;
    // Reopening gives the records writer an independent file position. Both
    // writers buffer sequentially; neither the offset table nor the vectors
    // need to be retained in memory.
    let mut record_file = file.reopen()?;
    record_file.seek(SeekFrom::Start(records_start))?;
    let mut records = BufWriter::new(record_file);
    let mut offsets = BufWriter::new(file.as_file());
    offsets.write_all(&VECTOR_INDEX_MAGIC)?;
    offsets.write_all(&VECTOR_INDEX_VERSION.to_le_bytes())?;
    offsets.write_all(&[VECTOR_INDEX_DOC_TYPE_ENCODING, 0])?;
    offsets.write_all(&dimension.to_le_bytes())?;
    offsets.write_all(&record_count.to_le_bytes())?;
    offsets.write_all(&offsets_start.to_le_bytes())?;
    offsets.write_all(&[0u8; 4])?;
    offsets.write_all(&generation)?;

    let file_size = {
        // The primary key is (doc_id, doc_type, model_id, chunk_index). Walk
        // its ordered keys and read blobs only for the selected type/slot.
        // Unary + keeps SQLite from dropping constant key components while
        // matching ORDER BY, which can otherwise allocate a temporary sorter
        // for all chunks of a long document. Both parameters are text.
        let mut stmt = snapshot.prepare(
            "SELECT doc_id, embedding FROM embeddings INDEXED BY sqlite_autoindex_embeddings_1
             WHERE +doc_type = ?1 AND +model_id = ?2
             ORDER BY doc_id, doc_type, model_id, chunk_index",
        )?;
        let mut offset = records_start;
        let mut written = 0;
        let mut code = 0;
        while let Some(kind) = decode_doc_type(code) {
            let mut rows = stmt.query(rusqlite::params![kind, model_id])?;
            while let Some(row) = rows.next()? {
                let id = row.get_ref(0)?.as_str()?;
                let embedding = row.get_ref(1)?.as_blob()?;
                ensure!(
                    embedding.len() == embedding_bytes,
                    "embedding byte length mismatch for doc_id '{id}' (type '{kind}'): expected {embedding_bytes}, got {}",
                    embedding.len()
                );
                let id_len = u16::try_from(id.len())
                    .map_err(|_| anyhow::anyhow!("doc_id exceeds maximum length of 65535 bytes"))?;
                offsets.write_all(&offset.to_le_bytes())?;
                records.write_all(&[code, 0])?;
                records.write_all(&id_len.to_le_bytes())?;
                records.write_all(id.as_bytes())?;
                records.write_all(embedding)?;
                offset = offset
                    .checked_add(4 + u64::from(id_len) + u64::try_from(embedding_bytes)?)
                    .ok_or_else(|| anyhow::anyhow!("vector index exceeds maximum size"))?;
                written += 1;
            }
            code += 1;
        }
        ensure!(
            written == record_count,
            "unknown document type in embedding slot '{model_id}'"
        );
        offset
    };
    offsets.flush()?;
    records.flush()?;
    drop(offsets);
    drop(records);
    snapshot.commit()?;
    file.as_file().sync_all()?;

    // Keep generation validation and the atomic rename together. A slow writer
    // cannot overwrite a newer generation's completed cache.
    let publication = rusqlite::Transaction::new_unchecked(
        storage.connection(),
        rusqlite::TransactionBehavior::Immediate,
    )?;
    ensure!(
        embedding_generation_tag(storage, &model_id)? == generation,
        "embedding slot '{model_id}' changed while writing vectors; retry the index write"
    );
    file.persist(index_path.join(filename))
        .map_err(|error| error.error)?;
    publication.commit()?;
    Ok(WriteVectorIndexStats {
        record_count: usize::try_from(record_count)?,
        file_size,
    })
}

/// Statistics from writing a vector index file.
#[derive(Debug, Clone, Copy)]
pub struct WriteVectorIndexStats {
    /// Number of embedding records written.
    pub record_count: usize,
    /// Total file size in bytes.
    pub file_size: u64,
}

/// Result of a vector search.
#[derive(Debug, Clone)]
pub struct VectorSearchResult {
    /// Document ID.
    pub doc_id: String,
    /// Document type (tweet, like, dm, grok).
    ///
    /// Uses `&'static str` to avoid allocations for the fixed set of types.
    pub doc_type: &'static str,
    /// Similarity score (cosine similarity, range -1.0 to 1.0).
    pub score: f32,
}

#[derive(Debug, Clone, Copy)]
struct RankedDocument<'a> {
    score: f32,
    id: &'a str,
    doc_type: &'static str,
}

impl PartialEq for RankedDocument<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for RankedDocument<'_> {}

impl PartialOrd for RankedDocument<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RankedDocument<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.id.cmp(other.id))
            .then_with(|| self.doc_type.cmp(other.doc_type))
    }
}

/// The best chunk score of each current winner. The cutoff can only improve,
/// so an evicted document need only be reconsidered when a later chunk beats it.
struct TopDocuments<'a> {
    limit: usize,
    ranked: BTreeSet<RankedDocument<'a>>,
    scores: HashMap<(&'a str, &'static str), f32>,
}

impl<'a> TopDocuments<'a> {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            ranked: BTreeSet::new(),
            scores: HashMap::new(),
        }
    }

    fn consider(&mut self, hit: RankedDocument<'a>) {
        if self.ranked.len() == self.limit && self.ranked.last().is_none_or(|worst| hit >= *worst) {
            return;
        }

        let key = (hit.id, hit.doc_type);
        if let Some(&previous) = self.scores.get(&key) {
            if !hit.score.total_cmp(&previous).is_gt() {
                return;
            }
            self.ranked.remove(&RankedDocument {
                score: previous,
                ..hit
            });
        } else if self.ranked.len() == self.limit
            && let Some(evicted) = self.ranked.pop_last()
        {
            self.scores.remove(&(evicted.id, evicted.doc_type));
        }
        self.scores.insert(key, hit.score);
        self.ranked.insert(hit);
    }

    #[cfg(feature = "parallel-search")]
    fn merge(mut self, other: Self) -> Self {
        for hit in other.ranked {
            self.consider(hit);
        }
        self
    }

    fn into_results(self) -> Vec<VectorSearchResult> {
        self.ranked
            .into_iter()
            .map(|hit| VectorSearchResult {
                doc_id: hit.id.to_owned(),
                doc_type: hit.doc_type,
                score: hit.score,
            })
            .collect()
    }
}

/// Mmap-backed vector index for fast similarity search without `SQLite`.
pub struct MmapVectorIndex {
    mmap: MmapFile,
    record_count: usize,
    dimension: usize,
    embedding_len: usize,
    offsets_range: std::ops::Range<usize>,
    generation: [u8; 32],
}

impl MmapVectorIndex {
    /// Open a memory-mapped vector index file.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be mapped or fails validation.
    pub fn open(path: &std::path::Path) -> Result<Self> {
        let mmap = MmapFile::open(path)?;
        let bytes = mmap.as_slice();
        validate_vector_index_layout(bytes)?;

        let header = parse_vector_index_header(bytes)?;
        let record_count = usize::try_from(header.record_count)
            .map_err(|_| anyhow::anyhow!("record count overflow"))?;
        let dimension =
            usize::try_from(header.dimension).map_err(|_| anyhow::anyhow!("dimension overflow"))?;
        let embedding_len = dimension
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("embedding length overflow"))?;

        let offsets_start = usize::try_from(header.offsets_start)
            .map_err(|_| anyhow::anyhow!("offsets start overflow"))?;
        let offsets_len = record_count
            .checked_mul(8)
            .ok_or_else(|| anyhow::anyhow!("offset table length overflow"))?;
        let offsets_end = offsets_start
            .checked_add(offsets_len)
            .ok_or_else(|| anyhow::anyhow!("offset table end overflow"))?;

        Ok(Self {
            mmap,
            record_count,
            dimension,
            embedding_len,
            offsets_range: offsets_start..offsets_end,
            generation: header.generation,
        })
    }

    /// Get number of records in the index.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.record_count
    }

    /// Check if the index is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.record_count == 0
    }

    /// Get embedding dimension for the index.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    /// Search for the top-k most similar vectors.
    #[must_use]
    pub fn search_top_k(
        &self,
        query: &[f32],
        k: usize,
        doc_types: Option<&[&str]>,
    ) -> Vec<VectorSearchResult> {
        self.search_filtered::<false>(query, k, doc_types, None)
    }

    fn search_filtered<const PARALLEL: bool>(
        &self,
        query: &[f32],
        k: usize,
        doc_types: Option<&[&str]>,
        ids: Option<&HashSet<String>>,
    ) -> Vec<VectorSearchResult> {
        if k == 0
            || self.record_count == 0
            || query.len() != self.dimension
            || ids.is_some_and(HashSet::is_empty)
        {
            return Vec::new();
        }

        let filter = DocTypeFilter::new(doc_types);
        if filter.as_ref().is_some_and(|f| f.is_empty()) {
            return Vec::new();
        }
        let bytes = self.mmap.as_slice();
        let Some(offsets_bytes) = bytes.get(self.offsets_range.clone()) else {
            return Vec::new();
        };

        #[cfg(feature = "parallel-search")]
        if PARALLEL && self.record_count >= 10_000 {
            use rayon::prelude::*;
            // Each record offset is eight bytes. Preserve all local top-k
            // winners so later chunks of a document can improve its rank.
            return offsets_bytes
                .par_chunks(1024 * 8)
                .map(|block| self.scan_offset_block(bytes, block, query, filter.as_ref(), ids, k))
                .reduce(|| TopDocuments::new(k), TopDocuments::merge)
                .into_results();
        }

        self.scan_offset_block(bytes, offsets_bytes, query, filter.as_ref(), ids, k)
            .into_results()
    }

    /// Scan a slice of 8-byte record offsets, retaining at most k distinct documents.
    fn scan_offset_block<'a>(
        &self,
        bytes: &'a [u8],
        offset_block: &[u8],
        query: &[f32],
        filter: Option<&DocTypeFilter>,
        ids: Option<&HashSet<String>>,
        k: usize,
    ) -> TopDocuments<'a> {
        let mut local_best = TopDocuments::new(k);

        for chunk in offset_block.chunks_exact(8) {
            let offset = usize::try_from(u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]))
            .unwrap_or(usize::MAX);
            let Some(record) = bytes.get(offset..) else {
                continue;
            };
            if record.len() < 4 {
                continue;
            }

            let doc_type_code = record[0];
            if filter.is_some_and(|f| !f.allows(doc_type_code)) {
                continue;
            }
            let Some(doc_type) = decode_doc_type(doc_type_code) else {
                continue;
            };

            let doc_id_len = u16::from_le_bytes([record[2], record[3]]) as usize;
            let doc_id_start = 4usize;
            let doc_id_end = doc_id_start.saturating_add(doc_id_len);
            let embedding_end = doc_id_end.saturating_add(self.embedding_len);
            if record.len() < embedding_end {
                continue;
            }

            let doc_id_bytes = &record[doc_id_start..doc_id_end];
            let Ok(id) = str::from_utf8(doc_id_bytes) else {
                continue;
            };
            if ids.is_some_and(|allowed| !allowed.contains(id)) {
                continue;
            }

            let embedding_bytes = &record[doc_id_end..embedding_end];
            let Some(score) = dot_product_f16_simd(query, embedding_bytes) else {
                continue;
            };

            local_best.consider(RankedDocument {
                id,
                doc_type,
                score,
            });
        }

        local_best
    }

    /// Search with parallel processing for large memory-mapped indices.
    ///
    /// Uses rayon to parallelize the scan across chunks of the offset table.
    /// Falls back to sequential search for small indices (< 10,000 records).
    #[cfg(feature = "parallel-search")]
    #[must_use]
    pub fn search_top_k_parallel(
        &self,
        query: &[f32],
        k: usize,
        doc_types: Option<&[&str]>,
    ) -> Vec<VectorSearchResult> {
        self.search_filtered::<true>(query, k, doc_types, None)
    }

    /// Get counts of embeddings by document type.
    #[must_use]
    pub fn type_counts(&self) -> std::collections::HashMap<String, usize> {
        let mut counts = std::collections::HashMap::new();
        let bytes = self.mmap.as_slice();
        let Some(offsets_bytes) = bytes.get(self.offsets_range.clone()) else {
            return counts;
        };

        for chunk in offsets_bytes.chunks_exact(8) {
            let offset = usize::try_from(u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]))
            .unwrap_or(usize::MAX);
            let Some(record) = bytes.get(offset..) else {
                continue;
            };
            if record.is_empty() {
                continue;
            }
            if let Some(doc_type) = decode_doc_type(record[0]) {
                *counts.entry(doc_type.to_string()).or_insert(0) += 1;
            }
        }
        counts
    }
}

/// Unified vector index interface wrapping either Mmap or In-Memory implementation.
pub enum VectorIndex {
    Mmap(MmapVectorIndex),
    InMemory(InMemoryVectorIndex),
}

impl VectorIndex {
    /// Load embeddings from a file into memory.
    ///
    /// Returns `Ok(None)` if the file doesn't exist.
    ///
    /// # Errors
    ///
    /// Returns an error if the file exists but cannot be read or is invalid.
    pub fn load_from_file(index_path: &std::path::Path) -> Result<Option<Self>> {
        InMemoryVectorIndex::load_from_file(index_path).map(|opt| opt.map(Self::InMemory))
    }

    /// Load the selected primary slot directly from storage into memory.
    ///
    /// # Errors
    ///
    /// Returns an error if loading from storage fails.
    pub fn load_from_storage(storage: &Storage) -> Result<Self> {
        let model_id = storage.primary_embedding_model_id()?;
        Self::load_from_storage_for_model(storage, &model_id)
    }

    /// Load one explicit model slot directly from storage into memory.
    ///
    /// # Errors
    ///
    /// Returns an error if loading or validating that slot's embeddings fails.
    pub fn load_from_storage_for_model(storage: &Storage, model_id: &str) -> Result<Self> {
        let index = InMemoryVectorIndex::load_from_storage_for_model(storage, model_id)?;
        Ok(Self::InMemory(index))
    }

    /// Load the primary slot's canonical file, falling back to the same SQLite slot.
    ///
    /// # Errors
    ///
    /// Returns an error if both file loading and storage loading fail.
    pub fn load_from_file_or_storage(
        index_path: &std::path::Path,
        storage: &Storage,
    ) -> Result<Self> {
        let model_id = storage.primary_embedding_model_id()?;
        Self::load_from_file_or_storage_for_model(index_path, storage, &model_id)
    }

    /// Load one slot's canonical file, falling back only to that slot in SQLite.
    ///
    /// An empty slot ignores any cache file left over from an earlier index.
    ///
    /// # Errors
    ///
    /// Returns an error for unsupported slots or failed storage reads.
    pub fn load_from_file_or_storage_for_model(
        index_path: &std::path::Path,
        storage: &Storage,
        model_id: &str,
    ) -> Result<Self> {
        let filename = vector_index_filename(model_id)?;
        match Self::load_current_named(index_path, storage, filename, model_id) {
            Ok(Some(index)) => return Ok(index),
            Ok(None) => {}
            Err(e) => {
                tracing::warn!(
                    "Failed to load current {filename}, falling back to SQLite slot '{model_id}': {e}"
                );
            }
        }

        // Fall back to storage (slow path, loads into memory)
        Self::load_from_storage_for_model(storage, model_id)
    }

    /// Load a canonical cache only when it represents the current SQLite slot.
    ///
    /// Missing files, empty slots, and stale generations return None. A cache
    /// published by an older file format returns an error, allowing callers to
    /// rebuild it or use SQLite. Record counts alone cannot detect a model switch.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid files, inconsistent slots, or storage errors.
    pub fn load_current_named(
        index_path: &std::path::Path,
        storage: &Storage,
        filename: &str,
        model_id: &str,
    ) -> Result<Option<Self>> {
        ensure!(
            filename == vector_index_filename(model_id)?,
            "vector filename '{filename}' does not belong to slot '{model_id}'"
        );
        let generation = embedding_generation_tag(storage, model_id)?;
        if generation == [0; 32] {
            // Legacy databases have no durable identity for an existing file.
            // A new cache write assigns one before taking its vector snapshot.
            return Ok(None);
        }
        let count = usize::try_from(storage.embedding_count_for_model(model_id)?)?;
        let file_path = index_path.join(filename);
        if count == 0 || !file_path.exists() {
            return Ok(None);
        }
        let index = MmapVectorIndex::open(&file_path)?;
        if index.generation != generation || index.len() != count {
            return Ok(None);
        }
        ensure!(
            embedding_generation_tag(storage, model_id)? == generation,
            "embedding slot '{model_id}' changed while loading its cache; retry the search"
        );
        Ok(Some(Self::Mmap(index)))
    }

    /// Try to load a named index file via mmap.
    ///
    /// Returns `Ok(None)` if the file does not exist.
    /// Returns `Ok(Some(..))` if the file was opened successfully.
    ///
    /// # Errors
    ///
    /// Returns an error if the file exists but cannot be read or is invalid.
    pub fn load_named(index_path: &std::path::Path, filename: &str) -> Result<Option<Self>> {
        let file_path = index_path.join(filename);
        if !file_path.exists() {
            return Ok(None);
        }
        let mmap_index = MmapVectorIndex::open(&file_path)?;
        Ok(Some(Self::Mmap(mmap_index)))
    }

    /// Get number of records.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Mmap(idx) => idx.len(),
            Self::InMemory(idx) => idx.len(),
        }
    }

    /// Check if empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Mmap(idx) => idx.is_empty(),
            Self::InMemory(idx) => idx.is_empty(),
        }
    }

    /// Get embedding dimension.
    #[must_use]
    #[allow(clippy::missing_const_for_fn)] // Cannot be const due to match on enum
    pub fn dimension(&self) -> usize {
        match self {
            Self::Mmap(idx) => idx.dimension(),
            Self::InMemory(idx) => idx.dimension(),
        }
    }

    /// Get type counts.
    #[must_use]
    pub fn type_counts(&self) -> std::collections::HashMap<String, usize> {
        match self {
            Self::Mmap(idx) => idx.type_counts(),
            Self::InMemory(idx) => idx.type_counts(),
        }
    }

    /// Search for top-k results.
    ///
    /// When the `parallel-search` feature is enabled, indices with at least
    /// 10,000 vectors are scanned in parallel.
    #[must_use]
    pub fn search_top_k(
        &self,
        query: &[f32],
        k: usize,
        doc_types: Option<&[&str]>,
    ) -> Vec<VectorSearchResult> {
        self.search_top_k_in_ids(query, k, doc_types, None)
    }

    /// Rank only documents in the supplied ID set. Type and ID restrictions
    /// are applied together before scoring any chunk or selecting top-k.
    #[must_use]
    pub fn search_top_k_in_ids(
        &self,
        query: &[f32],
        k: usize,
        doc_types: Option<&[&str]>,
        ids: Option<&HashSet<String>>,
    ) -> Vec<VectorSearchResult> {
        match self {
            Self::Mmap(idx) => idx.search_filtered::<true>(query, k, doc_types, ids),
            Self::InMemory(idx) => idx.search_filtered::<true>(query, k, doc_types, ids),
        }
    }

    /// Search for top-k results using parallel processing for large indices.
    #[cfg(feature = "parallel-search")]
    #[must_use]
    pub fn search_top_k_parallel(
        &self,
        query: &[f32],
        k: usize,
        doc_types: Option<&[&str]>,
    ) -> Vec<VectorSearchResult> {
        self.search_top_k_in_ids(query, k, doc_types, None)
    }
}

/// Immutable vectors and their source identity for one published model slot.
///
/// Callers retain this handle for a request and verify its generation again
/// before publishing results. Counts are computed once when the index loads.
pub struct VectorSnapshot {
    identity: SnapshotIdentity,
    index: VectorIndex,
    type_counts: HashMap<String, usize>,
}

impl VectorSnapshot {
    #[must_use]
    pub const fn index(&self) -> &VectorIndex {
        &self.index
    }

    #[must_use]
    pub const fn type_counts(&self) -> &HashMap<String, usize> {
        &self.type_counts
    }

    #[must_use]
    pub fn generation(&self) -> Option<&str> {
        self.identity.generation.as_deref()
    }

    /// Verify that this request still observes the snapshot's source and slot.
    ///
    /// # Errors
    ///
    /// Returns an error if the source differs, its generation changed, or the
    /// source identity cannot be read. Check again after scoring and hydration.
    pub fn ensure_current(&self, storage: &Storage) -> Result<()> {
        self.identity.ensure_current(storage)
    }
}

#[derive(Clone, PartialEq, Eq)]
struct SnapshotIdentity {
    database: Option<PathBuf>,
    model_id: String,
    generation: Option<String>,
}

impl SnapshotIdentity {
    fn resolve(storage: &Storage, model_id: &str) -> Result<Self> {
        // Validate the slot even when there is no file to open.
        vector_index_filename(model_id)?;
        let generation = storage.get_embedding_generation(model_id)?;
        if let Some(value) = &generation {
            ensure!(
                value.len() == 32 && value.as_bytes().iter().all(u8::is_ascii_hexdigit),
                "invalid embedding generation for slot '{model_id}'"
            );
        }
        Ok(Self {
            database: Self::database_path(storage)?,
            model_id: model_id.to_owned(),
            generation,
        })
    }

    fn database_path(storage: &Storage) -> Result<Option<PathBuf>> {
        storage
            .connection()
            .path()
            .filter(|path| !path.is_empty())
            .map(|path| {
                Path::new(path)
                    .canonicalize()
                    .context("Resolve vector snapshot archive path")
            })
            .transpose()
    }

    fn ensure_current(&self, storage: &Storage) -> Result<()> {
        ensure!(
            Self::database_path(storage)? == self.database,
            "Vector snapshot belongs to another archive"
        );
        ensure!(
            storage.get_embedding_generation(&self.model_id)? == self.generation,
            "Embedding generation for '{}' changed; retry with current vectors and model",
            self.model_id
        );
        Ok(())
    }
}

#[derive(PartialEq, Eq)]
struct SnapshotKey {
    identity: SnapshotIdentity,
    index_path: Option<PathBuf>,
}

impl SnapshotKey {
    fn new(identity: &SnapshotIdentity, index_path: Option<&Path>) -> Result<Option<Self>> {
        // Memory databases have no durable source identity. Legacy slots have
        // no publication identity. Neither can safely share a retained index.
        if identity.database.is_none() || identity.generation.is_none() {
            return Ok(None);
        }
        let index_path = index_path
            .map(|path| path.canonicalize().or_else(|_| std::path::absolute(path)))
            .transpose()
            .context("Resolve vector snapshot index path")?;
        Ok(Some(Self {
            identity: identity.clone(),
            index_path,
        }))
    }
}

struct CachedVectorSnapshot {
    key: SnapshotKey,
    snapshot: Arc<parking_lot::Mutex<Option<Arc<VectorSnapshot>>>>,
}

impl CachedVectorSnapshot {
    fn is_idle(&self) -> bool {
        // Loading callers and waiters lease the entry itself. Searches retain
        // the finished snapshot, so both kinds of active work prevent eviction.
        Arc::strong_count(&self.snapshot) == 1
            && self.snapshot.try_lock().is_some_and(|snapshot| {
                snapshot
                    .as_ref()
                    .is_none_or(|snapshot| Arc::strong_count(snapshot) == 1)
            })
    }
}

/// Bounded reuse of published vectors across requests and archive sources.
///
/// Loading is coordinated per source, slot, generation, and index directory.
/// No cache-wide lock is held while mapping files, reading SQLite vectors,
/// scoring, or releasing retired indexes. At most twelve snapshots may be
/// retained or loading; requests already using a snapshot keep it pinned.
pub struct VectorSnapshotCache {
    entries: parking_lot::Mutex<Vec<CachedVectorSnapshot>>,
    capacity: usize,
}

impl Default for VectorSnapshotCache {
    fn default() -> Self {
        Self {
            entries: parking_lot::Mutex::new(Vec::new()),
            capacity: 12,
        }
    }
}

impl VectorSnapshotCache {
    /// Load or reuse the current vector generation without caching query data.
    ///
    /// An absent or stale vector file falls back to the same SQLite slot, and
    /// that successful fallback is reusable too. In-memory databases and slots
    /// without a generation are loaded independently on every call.
    ///
    /// # Errors
    ///
    /// Returns source or vector-loading errors, generation changes, or an
    /// availability error when every retained snapshot is currently in use.
    pub fn load(
        &self,
        storage: &Storage,
        index_path: Option<&Path>,
        model_id: &str,
    ) -> Result<Arc<VectorSnapshot>> {
        self.load_with_loader(storage, index_path, model_id, |storage, path, slot| {
            path.map_or_else(
                || VectorIndex::load_from_storage_for_model(storage, slot),
                |path| VectorIndex::load_from_file_or_storage_for_model(path, storage, slot),
            )
        })
    }

    fn load_with_loader(
        &self,
        storage: &Storage,
        index_path: Option<&Path>,
        model_id: &str,
        loader: impl FnOnce(&Storage, Option<&Path>, &str) -> Result<VectorIndex>,
    ) -> Result<Arc<VectorSnapshot>> {
        let identity = SnapshotIdentity::resolve(storage, model_id)?;
        let key = SnapshotKey::new(&identity, index_path)?;
        let load = || {
            identity.ensure_current(storage)?;
            let index = loader(storage, index_path, model_id)?;
            let type_counts = index.type_counts();
            identity.ensure_current(storage)?;
            Ok(Arc::new(VectorSnapshot {
                identity,
                index,
                type_counts,
            }))
        };
        let Some(key) = key else {
            return load();
        };
        let entry = self.lease(key)?;
        let mut retained = entry.lock();
        if let Some(snapshot) = retained.as_ref() {
            snapshot.ensure_current(storage)?;
            return Ok(Arc::clone(snapshot));
        }
        let snapshot = load()?;
        *retained = Some(Arc::clone(&snapshot));
        Ok(snapshot)
    }

    fn lease(
        &self,
        key: SnapshotKey,
    ) -> Result<Arc<parking_lot::Mutex<Option<Arc<VectorSnapshot>>>>> {
        let mut entries = self.entries.lock();
        let mut retired = Vec::new();
        for position in (0..entries.len()).rev() {
            let entry = &entries[position];
            if entry.key.identity.database == key.identity.database
                && entry.key.identity.model_id == key.identity.model_id
                && entry.key.identity.generation != key.identity.generation
                && entry.key.index_path == key.index_path
                && entry.is_idle()
            {
                retired.push(entries.remove(position));
            }
        }
        if let Some(position) = entries.iter().position(|entry| entry.key == key) {
            let entry = entries.remove(position);
            let snapshot = Arc::clone(&entry.snapshot);
            entries.push(entry);
            drop(entries);
            drop(retired);
            return Ok(snapshot);
        }
        if entries.len() == self.capacity {
            let Some(position) = entries.iter().position(CachedVectorSnapshot::is_idle) else {
                drop(entries);
                drop(retired);
                anyhow::bail!("All vector snapshot cache slots are in use; retry the search");
            };
            retired.push(entries.remove(position));
        }
        let snapshot = Arc::new(parking_lot::Mutex::new(None));
        // Do not let a waiter initialize the replacement until the retired
        // index is released, even though destruction runs outside the map lock.
        let replacing = snapshot.lock();
        entries.push(CachedVectorSnapshot {
            key,
            snapshot: Arc::clone(&snapshot),
        });
        drop(entries);
        drop(retired);
        drop(replacing);
        Ok(snapshot)
    }
}

/// In-memory vector index for fast similarity search.
pub struct InMemoryVectorIndex {
    /// All stored vectors with their metadata.
    /// Uses `&'static str` for `doc_type` to avoid allocations.
    vectors: Vec<(String, &'static str, Vec<f32>)>, // (doc_id, doc_type, embedding)
    /// Embedding dimension.
    dimension: usize,
}

impl InMemoryVectorIndex {
    /// Create a new empty vector index.
    #[must_use]
    pub const fn new(dimension: usize) -> Self {
        Self {
            vectors: Vec::new(),
            dimension,
        }
    }

    /// Load the selected primary slot's embeddings from storage.
    ///
    /// # Errors
    ///
    /// Returns an error if loading from storage fails.
    pub fn load_from_storage(storage: &Storage) -> Result<Self> {
        let model_id = storage.primary_embedding_model_id()?;
        Self::load_from_storage_for_model(storage, &model_id)
    }

    /// Load only the embeddings belonging to one model slot.
    ///
    /// # Errors
    ///
    /// Returns an error if storage fails or the slot contains invalid dimensions.
    pub fn load_from_storage_for_model(storage: &Storage, model_id: &str) -> Result<Self> {
        let generation = embedding_generation_tag(storage, model_id)?;
        let embeddings = storage.load_all_embeddings_filtered(Some(model_id))?;
        ensure!(
            embedding_generation_tag(storage, model_id)? == generation,
            "embedding slot '{model_id}' changed while loading vectors; retry the search"
        );

        let dimension = embeddings.first().map_or(384, |(_, _, v)| v.len());
        ensure!(dimension > 0, "embedding dimension must be non-zero");
        for (doc_id, doc_type, embedding) in &embeddings {
            ensure!(
                embedding.len() == dimension,
                "embedding dimension mismatch in slot '{model_id}' for '{doc_type}:{doc_id}': expected {dimension}, got {}",
                embedding.len()
            );
        }

        // Intern doc_type strings to avoid allocations
        let vectors = embeddings
            .into_iter()
            .map(|(doc_id, doc_type, embedding)| (doc_id, intern_doc_type(&doc_type), embedding))
            .collect();

        Ok(Self { vectors, dimension })
    }

    /// Load embeddings from a vector index file.
    ///
    /// This is the fast path for semantic search - it reads the pre-computed
    /// index file directly instead of scanning `SQLite`.
    ///
    /// Returns `None` if the file doesn't exist. Returns an error if the file
    /// exists but is corrupt or has an unsupported version.
    ///
    /// # Errors
    ///
    /// Returns an error if the file exists but cannot be read or is invalid.
    #[allow(clippy::missing_panics_doc, clippy::cast_possible_truncation)]
    pub fn load_from_file(index_path: &std::path::Path) -> Result<Option<Self>> {
        use half::f16;
        use std::fs::File;
        use std::io::Read;
        use tracing::warn;

        let file_path = index_path.join(VECTOR_INDEX_FILENAME);
        if !file_path.exists() {
            return Ok(None);
        }

        // Read entire file into memory
        let mut file = File::open(&file_path)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;

        // Validate header and layout
        if let Err(e) = validate_vector_index_layout(&bytes) {
            warn!("Vector index file is invalid, falling back to DB: {}", e);
            return Ok(None);
        }

        let header = parse_vector_index_header(&bytes)?;
        let dimension = header.dimension as usize;
        let record_count = header.record_count as usize;
        let offsets_start = header.offsets_start as usize;
        let embedding_bytes = dimension * 2; // F16 = 2 bytes per float

        // Parse offset table
        let offsets_end = offsets_start + record_count * 8;
        let offsets_slice = &bytes[offsets_start..offsets_end];

        // Pre-allocate vector storage
        let mut vectors = Vec::with_capacity(record_count);

        // Parse each record
        for offset_chunk in offsets_slice.chunks_exact(8) {
            let offset = u64::from_le_bytes([
                offset_chunk[0],
                offset_chunk[1],
                offset_chunk[2],
                offset_chunk[3],
                offset_chunk[4],
                offset_chunk[5],
                offset_chunk[6],
                offset_chunk[7],
            ]) as usize;

            let record = &bytes[offset..];

            // Parse record header
            let doc_type_code = record[0];
            let doc_id_len = u16::from_le_bytes([record[2], record[3]]) as usize;

            // Extract doc_id
            let doc_id_start = 4;
            let doc_id_bytes = &record[doc_id_start..doc_id_start + doc_id_len];
            let doc_id = std::str::from_utf8(doc_id_bytes)
                .map_err(|_| anyhow::anyhow!("invalid UTF-8 in doc_id"))?
                .to_string();

            // Decode doc_type (already &'static str)
            let doc_type = decode_doc_type(doc_type_code)
                .ok_or_else(|| anyhow::anyhow!("unknown doc_type code: {doc_type_code}"))?;

            // Extract and convert embedding F16 -> f32
            let embedding_start = doc_id_start + doc_id_len;
            let embedding_slice = &record[embedding_start..embedding_start + embedding_bytes];
            let embedding: Vec<f32> = embedding_slice
                .chunks_exact(2)
                .map(|chunk| f16::from_le_bytes([chunk[0], chunk[1]]).to_f32())
                .collect();

            vectors.push((doc_id, doc_type, embedding));
        }

        Ok(Some(Self { vectors, dimension }))
    }

    /// Add a vector to the index.
    ///
    /// The `doc_type` is interned to a static reference.
    pub fn add(&mut self, doc_id: String, doc_type: &str, embedding: Vec<f32>) {
        debug_assert_eq!(
            embedding.len(),
            self.dimension,
            "embedding dimension mismatch"
        );
        self.vectors
            .push((doc_id, intern_doc_type(doc_type), embedding));
    }

    /// Get the number of vectors in the index.
    #[must_use]
    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    /// Check if the index is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }

    /// Get counts of embeddings by document type.
    #[must_use]
    pub fn type_counts(&self) -> std::collections::HashMap<String, usize> {
        // Count using static strings first (no allocations during counting)
        let mut static_counts: std::collections::HashMap<&'static str, usize> =
            std::collections::HashMap::with_capacity(4);
        for (_, doc_type, _) in &self.vectors {
            *static_counts.entry(*doc_type).or_insert(0) += 1;
        }
        // Convert to String only for the final result (at most 4 entries)
        static_counts
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect()
    }

    /// Get the embedding dimension.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    /// Search for the top-k most similar vectors.
    ///
    /// Uses SIMD-accelerated dot product for fast computation.
    /// Results are sorted by score (descending), then by `doc_id` (ascending)
    /// for deterministic ordering.
    #[must_use]
    pub fn search_top_k(
        &self,
        query: &[f32],
        k: usize,
        doc_types: Option<&[&str]>,
    ) -> Vec<VectorSearchResult> {
        self.search_filtered::<false>(query, k, doc_types, None)
    }

    fn search_filtered<const PARALLEL: bool>(
        &self,
        query: &[f32],
        k: usize,
        doc_types: Option<&[&str]>,
        ids: Option<&HashSet<String>>,
    ) -> Vec<VectorSearchResult> {
        if k == 0
            || self.is_empty()
            || query.len() != self.dimension
            || ids.is_some_and(HashSet::is_empty)
        {
            return Vec::new();
        }

        let filter = doc_types.map(DocTypeFilter::from_types);
        if let Some(f) = &filter {
            if f.is_empty() {
                return Vec::new();
            }
        }

        #[cfg(feature = "parallel-search")]
        if PARALLEL && self.len() >= 10_000 {
            use rayon::prelude::*;
            return self
                .vectors
                .par_chunks(1024)
                .map(|block| Self::score_block(block, query, filter.as_ref(), ids, k))
                .reduce(|| TopDocuments::new(k), TopDocuments::merge)
                .into_results();
        }

        Self::score_block(&self.vectors, query, filter.as_ref(), ids, k).into_results()
    }

    fn score_block<'a>(
        vectors: &'a [(String, &'static str, Vec<f32>)],
        query: &[f32],
        filter: Option<&DocTypeFilter>,
        ids: Option<&HashSet<String>>,
        k: usize,
    ) -> TopDocuments<'a> {
        let mut best = TopDocuments::new(k);
        for (id, doc_type, embedding) in vectors {
            if filter.is_some_and(|f| !f.allows_str(doc_type))
                || ids.is_some_and(|allowed| !allowed.contains(id))
            {
                continue;
            }
            best.consider(RankedDocument {
                id,
                doc_type,
                score: dot_product_simd(query, embedding),
            });
        }
        best
    }

    /// Search with parallel processing for large indices.
    ///
    /// Uses rayon to parallelize the search across multiple CPU cores.
    /// Falls back to sequential search for small indices. Scores are reduced
    /// per document before top-k, matching [`Self::search_top_k`].
    #[cfg(feature = "parallel-search")]
    #[must_use]
    pub fn search_top_k_parallel(
        &self,
        query: &[f32],
        k: usize,
        doc_types: Option<&[&str]>,
    ) -> Vec<VectorSearchResult> {
        self.search_filtered::<true>(query, k, doc_types, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::l2_normalize;

    fn counted_snapshot(
        cache: &VectorSnapshotCache,
        storage: &Storage,
        path: Option<&Path>,
        slot: &str,
        loads: &std::sync::atomic::AtomicUsize,
    ) -> Result<Arc<VectorSnapshot>> {
        cache.load_with_loader(storage, path, slot, |storage, path, slot| {
            loads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            path.map_or_else(
                || VectorIndex::load_from_storage_for_model(storage, slot),
                |path| VectorIndex::load_from_file_or_storage_for_model(path, storage, slot),
            )
        })
    }

    #[test]
    fn snapshot_cache_reuses_file_generations_and_keeps_queries_and_types_separate() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dir = tempfile::tempdir()?;
        let database = dir.path().join("archive.db");
        let storage = Storage::open(&database)?;
        let cache = VectorSnapshotCache::default();
        let loads = AtomicUsize::new(0);
        for slot in ["default", "fast", "quality"] {
            storage.store_embedding_with_model("same-id", "tweet", &[1.0, 0.0], None, slot)?;
            storage.store_embedding_with_model("same-id", "like", &[0.0, 1.0], None, slot)?;
            write_vector_index_named(
                dir.path(),
                &storage,
                vector_index_filename(slot)?,
                Some(slot),
            )?;
            let first = counted_snapshot(&cache, &storage, Some(dir.path()), slot, &loads)?;
            assert!(matches!(first.index(), VectorIndex::Mmap(_)));
            let reader = Storage::open_existing(dir.path().join(".").join("archive.db"))?;
            let second = counted_snapshot(&cache, &reader, Some(dir.path()), slot, &loads)?;
            assert!(Arc::ptr_eq(&first, &second));
            assert_eq!(first.type_counts().get("tweet"), Some(&1));
            assert_eq!(first.type_counts().get("like"), Some(&1));
            assert_eq!(
                first.index().search_top_k(&[1.0, 0.0], 1, None)[0].doc_type,
                "tweet"
            );
            assert_eq!(
                second.index().search_top_k(&[0.0, 1.0], 1, None)[0].doc_type,
                "like"
            );
            second.ensure_current(&reader)?;
        }
        assert_eq!(loads.load(Ordering::SeqCst), 3);
        Ok(())
    }

    #[test]
    fn snapshot_cache_refreshes_same_count_dimensions_and_reuses_sqlite_fallback() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dir = tempfile::tempdir()?;
        let storage = Storage::open(dir.path().join("archive.db"))?;
        storage.store_embedding("status", "tweet", &[1.0, 0.0], None)?;
        write_vector_index(dir.path(), &storage)?;
        let cache = VectorSnapshotCache::default();
        let loads = AtomicUsize::new(0);
        let old = counted_snapshot(&cache, &storage, Some(dir.path()), "default", &loads)?;
        storage.store_embedding("status", "tweet", &[0.0, 1.0, 0.0], None)?;
        assert!(old.ensure_current(&storage).is_err());
        let current = counted_snapshot(&cache, &storage, Some(dir.path()), "default", &loads)?;
        assert!(!Arc::ptr_eq(&old, &current));
        assert!(matches!(current.index(), VectorIndex::InMemory(_)));
        assert_eq!(old.index().len(), current.index().len());
        assert_eq!(current.index().dimension(), 3);
        assert_eq!(
            current.index().search_top_k(&[0.0, 1.0, 0.0], 1, None)[0].doc_id,
            "status"
        );
        let again = counted_snapshot(&cache, &storage, Some(dir.path()), "default", &loads)?;
        assert!(Arc::ptr_eq(&current, &again));
        assert_eq!(loads.load(Ordering::SeqCst), 2);

        // Publishing a matching file does not change these immutable vectors.
        write_vector_index(dir.path(), &storage)?;
        let repaired = counted_snapshot(&cache, &storage, Some(dir.path()), "default", &loads)?;
        assert!(Arc::ptr_eq(&current, &repaired));
        storage.set_embedding_model("default", "hash-fnv1a-384")?;
        assert!(current.ensure_current(&storage).is_err());
        let relabeled = counted_snapshot(&cache, &storage, Some(dir.path()), "default", &loads)?;
        assert!(!Arc::ptr_eq(&current, &relabeled));
        assert_eq!(loads.load(Ordering::SeqCst), 3);
        Ok(())
    }

    #[test]
    fn snapshot_cache_separates_archives_and_slots_with_equal_generation_strings() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let first = Storage::open(dir.path().join("first.db"))?;
        let second = Storage::open(dir.path().join("second.db"))?;
        first.store_embedding("first-account", "tweet", &[1.0, 0.0], None)?;
        second.store_embedding("second-account", "dm", &[0.0, 1.0], None)?;
        first.store_embedding_with_model("fast-only", "like", &[0.0, 1.0], None, "fast")?;
        let generation = "a".repeat(32);
        for storage in [&first, &second] {
            storage.set_meta("embedding_generation.default", &generation)?;
        }
        first.set_meta("embedding_generation.fast", &generation)?;
        let cache = VectorSnapshotCache::default();
        let a = cache.load(&first, None, "default")?;
        let b = cache.load(&second, None, "default")?;
        let fast = cache.load(&first, None, "fast")?;
        assert!(!Arc::ptr_eq(&a, &b));
        assert!(!Arc::ptr_eq(&a, &fast));
        assert_eq!(
            a.index().search_top_k(&[1.0, 0.0], 1, None)[0].doc_id,
            "first-account"
        );
        assert_eq!(
            b.index().search_top_k(&[0.0, 1.0], 1, None)[0].doc_id,
            "second-account"
        );
        assert_eq!(
            fast.index().search_top_k(&[0.0, 1.0], 1, None)[0].doc_id,
            "fast-only"
        );
        assert!(a.ensure_current(&second).is_err());
        Ok(())
    }

    #[test]
    fn snapshot_cache_never_retains_memory_databases_or_unversioned_slots() -> Result<()> {
        let cache = VectorSnapshotCache::default();
        let memory = Storage::open_memory()?;
        memory.store_embedding("memory", "tweet", &[1.0], None)?;
        let first = cache.load(&memory, None, "default")?;
        let second = cache.load(&memory, None, "default")?;
        assert!(!Arc::ptr_eq(&first, &second));

        let dir = tempfile::tempdir()?;
        let storage = Storage::open(dir.path().join("legacy.db"))?;
        storage.store_embedding("legacy", "tweet", &[1.0], None)?;
        storage.connection().execute(
            "DELETE FROM meta WHERE key = 'embedding_generation.default'",
            [],
        )?;
        let first = cache.load(&storage, None, "default")?;
        let second = cache.load(&storage, None, "default")?;
        assert!(!Arc::ptr_eq(&first, &second));
        assert!(cache.entries.lock().is_empty());
        Ok(())
    }

    #[test]
    fn snapshot_cache_pins_active_reads_and_evicts_only_idle_lru_entries() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dir = tempfile::tempdir()?;
        let storage = Storage::open(dir.path().join("archive.db"))?;
        for slot in ["default", "fast", "quality"] {
            storage.store_embedding_with_model(slot, "tweet", &[1.0], None, slot)?;
        }
        let cache = VectorSnapshotCache {
            capacity: 2,
            ..VectorSnapshotCache::default()
        };
        let loads = AtomicUsize::new(0);
        let first = counted_snapshot(&cache, &storage, None, "default", &loads)?;
        let second = counted_snapshot(&cache, &storage, None, "fast", &loads)?;
        assert!(counted_snapshot(&cache, &storage, None, "quality", &loads).is_err());
        assert_eq!(loads.load(Ordering::SeqCst), 2);
        let first_weak = Arc::downgrade(&first);
        let second_weak = Arc::downgrade(&second);
        drop(first);
        drop(second);
        drop(counted_snapshot(&cache, &storage, None, "default", &loads)?);
        let third = counted_snapshot(&cache, &storage, None, "quality", &loads)?;
        assert!(first_weak.upgrade().is_some());
        assert!(second_weak.upgrade().is_none());
        assert_eq!(cache.entries.lock().len(), 2);
        assert_eq!(loads.load(Ordering::SeqCst), 3);
        assert_eq!(
            third.index().search_top_k(&[1.0], 1, None)[0].doc_id,
            "quality"
        );
        Ok(())
    }

    #[test]
    fn snapshot_cache_retires_idle_old_generations_before_reaching_capacity() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let storage = Storage::open(dir.path().join("archive.db"))?;
        let cache = VectorSnapshotCache::default();
        let mut retired = Vec::new();
        for dimension in 1..=5 {
            storage.store_embedding("status", "tweet", &vec![1.0; dimension], None)?;
            let snapshot = cache.load(&storage, None, "default")?;
            assert_eq!(snapshot.index().dimension(), dimension);
            assert_eq!(cache.entries.lock().len(), 1);
            assert!(
                retired
                    .iter()
                    .all(|old: &std::sync::Weak<VectorSnapshot>| old.upgrade().is_none())
            );
            retired.push(Arc::downgrade(&snapshot));
        }

        // A request may still be scoring an old generation when another
        // request selects its replacement. Retire that old snapshot on a
        // later cache hit as soon as the earlier request releases its handle.
        let pinned = cache.load(&storage, None, "default")?;
        let pinned_weak = Arc::downgrade(&pinned);
        storage.store_embedding("status", "tweet", &[1.0, 0.0], None)?;
        let current = cache.load(&storage, None, "default")?;
        assert_eq!(cache.entries.lock().len(), 2);
        assert!(pinned_weak.upgrade().is_some());
        drop(pinned);
        let reused = cache.load(&storage, None, "default")?;
        assert!(Arc::ptr_eq(&current, &reused));
        assert_eq!(cache.entries.lock().len(), 1);
        assert!(pinned_weak.upgrade().is_none());
        Ok(())
    }

    #[test]
    fn snapshot_cache_retries_failed_loads_and_rejects_mid_load_publication() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let storage = Storage::open(dir.path().join("archive.db"))?;
        storage.store_embedding("status", "tweet", &[1.0, 0.0], None)?;
        let cache = VectorSnapshotCache::default();
        let failed = cache.load_with_loader(&storage, None, "default", |_, _, _| {
            anyhow::bail!("Transient vector read failure")
        });
        assert!(failed.is_err());
        let changed = cache.load_with_loader(&storage, None, "default", |storage, _, slot| {
            let index = VectorIndex::load_from_storage_for_model(storage, slot)?;
            storage.store_embedding("status", "tweet", &[0.0, 1.0, 0.0], None)?;
            Ok(index)
        });
        assert!(changed.is_err());
        let current = cache.load(&storage, None, "default")?;
        assert_eq!(current.index().dimension(), 3);
        current.ensure_current(&storage)?;
        Ok(())
    }

    #[test]
    fn snapshot_cache_coordinates_cold_loads_without_blocking_another_slot() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::mpsc;
        use std::time::Duration;

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("archive.db");
        let storage = Storage::open(&path)?;
        storage.store_embedding("primary", "tweet", &[1.0, 0.0], None)?;
        storage.store_embedding_with_model("fast", "tweet", &[0.0, 1.0], None, "fast")?;
        let cache = VectorSnapshotCache::default();
        let loads = AtomicUsize::new(0);
        std::thread::scope(|scope| -> Result<()> {
            let cache = &cache;
            let loads = &loads;
            let path = &path;
            let (entered_tx, entered_rx) = mpsc::channel();
            let (release_tx, release_rx) = mpsc::channel();
            let first = scope.spawn(move || -> Result<_> {
                let storage = Storage::open_existing(path)?;
                cache.load_with_loader(&storage, None, "default", |storage, _, slot| {
                    loads.fetch_add(1, Ordering::SeqCst);
                    entered_tx.send(())?;
                    release_rx.recv_timeout(Duration::from_secs(10))?;
                    VectorIndex::load_from_storage_for_model(storage, slot)
                })
            });
            entered_rx.recv_timeout(Duration::from_secs(5))?;
            let second = scope.spawn(move || -> Result<_> {
                let storage = Storage::open_existing(path)?;
                counted_snapshot(cache, &storage, None, "default", loads)
            });
            let (other_tx, other_rx) = mpsc::channel();
            let other = scope.spawn(move || -> Result<_> {
                let storage = Storage::open_existing(path)?;
                let result = counted_snapshot(cache, &storage, None, "fast", loads);
                other_tx.send(result.is_ok())?;
                result
            });
            let independently_finished = other_rx.recv_timeout(Duration::from_secs(5));
            // Always release the first loader before making assertions or joining.
            release_tx.send(())?;
            let first = first.join().expect("primary loader panicked")?;
            let second = second.join().expect("same-key loader panicked")?;
            let other = other.join().expect("other-slot loader panicked")?;
            assert!(independently_finished?);
            assert!(Arc::ptr_eq(&first, &second));
            assert_eq!(loads.load(Ordering::SeqCst), 2);
            assert_eq!(
                other.index().search_top_k(&[0.0, 1.0], 1, None)[0].doc_id,
                "fast"
            );
            Ok(())
        })
    }

    #[test]
    fn tied_cutoff_uses_document_identity_in_all_backends() -> Result<()> {
        let storage = Storage::open_memory()?;
        let mut memory = InMemoryVectorIndex::new(2);
        for (id, kind) in [("z", "tweet"), ("a", "tweet"), ("a", "like")] {
            storage.store_embedding(id, kind, &[1.0, 0.0], None)?;
            memory.add(id.to_string(), kind, vec![1.0, 0.0]);
        }
        let dir = tempfile::tempdir()?;
        write_vector_index(dir.path(), &storage)?;
        let mmap = MmapVectorIndex::open(&dir.path().join(VECTOR_INDEX_FILENAME))?;
        for k in [1, 2, usize::MAX] {
            let expected = [("a", "like"), ("a", "tweet"), ("z", "tweet")];
            for hits in [
                memory.search_top_k(&[1.0, 0.0], k, None),
                mmap.search_top_k(&[1.0, 0.0], k, None),
            ] {
                let actual: Vec<_> = hits
                    .iter()
                    .map(|h| (h.doc_id.as_str(), h.doc_type))
                    .collect();
                assert_eq!(actual, &expected[..k.min(expected.len())]);
            }
        }
        Ok(())
    }

    #[test]
    fn later_chunks_can_return_an_evicted_document_to_top_k() {
        let mut memory = InMemoryVectorIndex::new(1);
        for (id, score) in [
            ("a", 0.5),
            ("b", 0.6),
            ("c", 0.7),
            ("a", 0.8),
            ("a", 0.4),
            ("b", 0.3),
            ("c", 0.9),
        ] {
            memory.add(id.to_owned(), "tweet", vec![score]);
        }
        let winners = memory.search_top_k(&[1.0], 2, None);
        let scores: Vec<_> = winners
            .iter()
            .map(|hit| (hit.doc_id.as_str(), hit.score))
            .collect();
        assert_eq!(scores, [("c", 0.9), ("a", 0.8)]);
    }

    #[cfg(feature = "parallel-search")]
    #[test]
    fn partition_winners_match_exhaustive_chunk_ranking() {
        // Many noncontiguous chunks per document, tied positive/negative scores,
        // and the same document ID in multiple types on either side of a cutoff.
        let ids: Vec<_> = (0..151).map(|n| format!("doc-{n}")).collect();
        let mut records: Vec<_> = (0_u32..20_000)
            .map(|i| RankedDocument {
                id: ids[i as usize % ids.len()].as_str(),
                doc_type: if i % 2 == 0 { "tweet" } else { "like" },
                score: f32::from(i16::try_from((i * 19 / 5) % 37).unwrap()) - 18.0,
            })
            .collect();
        let k = 23;
        let mut combined = TopDocuments::new(k);
        for block in records.chunks(317) {
            let mut local = TopDocuments::new(k);
            for &hit in block {
                local.consider(hit);
                assert!(local.ranked.len() <= k && local.scores.len() <= k);
            }
            combined = combined.merge(local);
        }
        records.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then(a.id.cmp(b.id))
                .then(a.doc_type.cmp(b.doc_type))
        });
        let mut seen = std::collections::HashSet::new();
        let expected: Vec<_> = records
            .into_iter()
            .filter(|r| seen.insert((r.id, r.doc_type)))
            .take(k)
            .collect();
        assert_eq!(combined.ranked.into_iter().collect::<Vec<_>>(), expected);
    }

    #[test]
    fn chunks_rank_unique_documents_before_top_k_in_all_backends() -> Result<()> {
        let storage = Storage::open_memory()?;
        let ranges: Vec<_> = (0..20).map(|i| (i..i + 1, [0; 32])).collect();
        let mut vectors = vec![vec![0.9, 0.1]; 20];
        vectors[19] = vec![1.0, 0.0]; // Best match is in the last chunk.
        storage.store_document_chunks("long", "tweet", "default", &ranges, &vectors)?;
        storage.store_embedding("other", "tweet", &[0.8, 0.2], None)?;
        storage.store_embedding("long", "like", &[0.7, 0.3], None)?;
        let dir = tempfile::tempdir()?;
        write_vector_index(dir.path(), &storage)?;
        let memory = InMemoryVectorIndex::load_from_storage(&storage)?;
        let file = InMemoryVectorIndex::load_from_file(dir.path())?.unwrap();
        let mmap = MmapVectorIndex::open(&dir.path().join(VECTOR_INDEX_FILENAME))?;
        for results in [
            memory.search_top_k(&[1.0, 0.0], 2, Some(&["tweet"])),
            file.search_top_k(&[1.0, 0.0], 2, Some(&["tweet"])),
            mmap.search_top_k(&[1.0, 0.0], 2, Some(&["tweet"])),
        ] {
            assert_eq!(results.len(), 2);
            assert_eq!(results[0].doc_id, "long");
            assert_eq!(results[0].score, 1.0);
            assert_eq!(results[1].doc_id, "other");
        }
        assert_eq!(mmap.search_top_k(&[1.0, 0.0], 10, None).len(), 3);

        for index in [VectorIndex::InMemory(memory), VectorIndex::Mmap(mmap)] {
            // "long" wins the unscoped search. With k=1 an ID filter applied
            // after ranking would lose "other" completely.
            let allowed = HashSet::from(["other".to_owned()]);
            let hits = index.search_top_k_in_ids(&[1.0, 0.0], 1, Some(&["tweet"]), Some(&allowed));
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].doc_id, "other");

            let allowed = HashSet::from(["long".to_owned()]);
            let hits = index.search_top_k_in_ids(&[1.0, 0.0], 2, Some(&["tweet"]), Some(&allowed));
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].doc_id, "long");
            assert_eq!(hits[0].doc_type, "tweet");
            assert_eq!(hits[0].score, 1.0);
            assert!(
                index
                    .search_top_k_in_ids(&[1.0, 0.0], 2, None, Some(&HashSet::new()))
                    .is_empty()
            );
        }
        Ok(())
    }

    #[cfg(feature = "parallel-search")]
    #[test]
    fn parallel_chunks_do_not_crowd_out_other_posts() {
        let mut index = InMemoryVectorIndex::new(2);
        for _ in 0..10_100 {
            index.add("long".to_string(), "tweet", vec![1.0, 0.0]);
        }
        index.add("other".to_string(), "tweet", vec![0.8, 0.2]);
        let hits = index.search_top_k_parallel(&[1.0, 0.0], 2, None);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].doc_id, "long");
        assert_eq!(hits[1].doc_id, "other");
        assert_eq!(index.search_top_k_parallel(&[1.0], 2, None).len(), 0);
        assert_eq!(index.search_top_k_parallel(&[1.0, 0.0], 0, None).len(), 0);
        let allowed = HashSet::from(["other".to_owned()]);
        let hits = VectorIndex::InMemory(index)
            .search_top_k_in_ids(&[1.0, 0.0], 1, Some(&["tweet"]), Some(&allowed));
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, "other");
    }

    #[allow(clippy::cast_precision_loss)]
    fn create_test_vector(seed: u32, dim: usize) -> Vec<f32> {
        let mut vec: Vec<f32> = (0..dim)
            .map(|i| ((seed as usize * 17 + i * 13) % 100) as f32 / 100.0)
            .collect();
        l2_normalize(&mut vec);
        vec
    }

    fn build_vector_index_bytes(dimension: u32, records: &[(u8, &str)]) -> Vec<u8> {
        let offsets_start = VECTOR_INDEX_HEADER_LEN as u64;
        let offsets_len = records.len() * 8;
        let records_start = offsets_start + offsets_len as u64;

        let mut offsets: Vec<u64> = Vec::with_capacity(records.len());
        let mut record_bytes: Vec<u8> = Vec::new();
        let mut current_offset = records_start;

        for (doc_type, doc_id) in records {
            offsets.push(current_offset);
            let doc_id_bytes = doc_id.as_bytes();
            let doc_id_len = u16::try_from(doc_id_bytes.len()).expect("doc_id length fits u16");
            let embedding_len = dimension as usize * 2;

            record_bytes.push(*doc_type);
            record_bytes.push(0);
            record_bytes.extend_from_slice(&doc_id_len.to_le_bytes());
            record_bytes.extend_from_slice(doc_id_bytes);
            record_bytes.extend(std::iter::repeat_n(0u8, embedding_len));

            let record_len = 4 + doc_id_bytes.len() + embedding_len;
            current_offset = current_offset
                .checked_add(record_len as u64)
                .expect("record offset overflow");
        }

        let mut bytes = Vec::new();
        bytes.extend_from_slice(&VECTOR_INDEX_MAGIC);
        bytes.extend_from_slice(&VECTOR_INDEX_VERSION.to_le_bytes());
        bytes.push(VECTOR_INDEX_DOC_TYPE_ENCODING);
        bytes.push(0);
        bytes.extend_from_slice(&dimension.to_le_bytes());
        bytes.extend_from_slice(&(records.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&offsets_start.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&[0u8; 32]); // no SQLite generation for this fixture

        for offset in offsets {
            bytes.extend_from_slice(&offset.to_le_bytes());
        }
        bytes.extend_from_slice(&record_bytes);

        bytes
    }

    #[test]
    fn test_vector_index_layout_validation_ok() {
        let bytes = build_vector_index_bytes(3, &[(0, "doc1"), (1, "doc2")]);
        validate_vector_index_layout(&bytes).unwrap();
    }

    #[test]
    fn migration_dot_product_path_matches_manual_dot() {
        let query = [0.25_f32, -0.5, 0.75, 1.0];
        let stored = [0.5_f32, 0.25, -1.0, 0.4];

        let mut encoded = Vec::with_capacity(stored.len() * 2);
        for value in stored {
            encoded.extend_from_slice(&half::f16::from_f32(value).to_le_bytes());
        }

        let expected: f32 = query.iter().zip(stored.iter()).map(|(q, s)| q * s).sum();
        let actual = dot_product_f16_simd(&query, &encoded).expect("dot product score");
        assert!(
            (actual - expected).abs() < 1e-3,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn test_vector_index_layout_invalid_magic() {
        let mut bytes = build_vector_index_bytes(3, &[(0, "doc1")]);
        bytes[0] = b'Z';
        assert!(validate_vector_index_layout(&bytes).is_err());
    }

    #[test]
    fn test_vector_index_layout_invalid_offsets() {
        let mut bytes = build_vector_index_bytes(3, &[(0, "doc1")]);
        let offsets_start = u64::from_le_bytes([
            bytes[20], bytes[21], bytes[22], bytes[23], bytes[24], bytes[25], bytes[26], bytes[27],
        ]);
        let bad_offset = offsets_start + 8 + 10_000;
        let start = VECTOR_INDEX_HEADER_LEN;
        bytes[start..start + 8].copy_from_slice(&bad_offset.to_le_bytes());
        assert!(validate_vector_index_layout(&bytes).is_err());
    }

    #[test]
    fn test_vector_index_layout_invalid_doc_type() {
        let mut bytes = build_vector_index_bytes(3, &[(0, "doc1")]);
        let record_offset = usize::try_from(u64::from_le_bytes([
            bytes[VECTOR_INDEX_HEADER_LEN],
            bytes[VECTOR_INDEX_HEADER_LEN + 1],
            bytes[VECTOR_INDEX_HEADER_LEN + 2],
            bytes[VECTOR_INDEX_HEADER_LEN + 3],
            bytes[VECTOR_INDEX_HEADER_LEN + 4],
            bytes[VECTOR_INDEX_HEADER_LEN + 5],
            bytes[VECTOR_INDEX_HEADER_LEN + 6],
            bytes[VECTOR_INDEX_HEADER_LEN + 7],
        ]))
        .unwrap();
        bytes[record_offset] = 9;
        assert!(validate_vector_index_layout(&bytes).is_err());
    }

    #[test]
    fn test_vector_index_layout_invalid_doc_id_len() {
        let mut bytes = build_vector_index_bytes(3, &[(0, "doc1")]);
        let record_offset = usize::try_from(u64::from_le_bytes([
            bytes[VECTOR_INDEX_HEADER_LEN],
            bytes[VECTOR_INDEX_HEADER_LEN + 1],
            bytes[VECTOR_INDEX_HEADER_LEN + 2],
            bytes[VECTOR_INDEX_HEADER_LEN + 3],
            bytes[VECTOR_INDEX_HEADER_LEN + 4],
            bytes[VECTOR_INDEX_HEADER_LEN + 5],
            bytes[VECTOR_INDEX_HEADER_LEN + 6],
            bytes[VECTOR_INDEX_HEADER_LEN + 7],
        ]))
        .unwrap();
        let doc_id_len_offset = record_offset + 2;
        bytes[doc_id_len_offset..doc_id_len_offset + 2].copy_from_slice(&u16::MAX.to_le_bytes());
        assert!(validate_vector_index_layout(&bytes).is_err());
    }

    #[test]
    fn test_vector_index_layout_invalid_utf8() {
        let mut bytes = build_vector_index_bytes(3, &[(0, "doc1")]);
        let record_offset = usize::try_from(u64::from_le_bytes([
            bytes[VECTOR_INDEX_HEADER_LEN],
            bytes[VECTOR_INDEX_HEADER_LEN + 1],
            bytes[VECTOR_INDEX_HEADER_LEN + 2],
            bytes[VECTOR_INDEX_HEADER_LEN + 3],
            bytes[VECTOR_INDEX_HEADER_LEN + 4],
            bytes[VECTOR_INDEX_HEADER_LEN + 5],
            bytes[VECTOR_INDEX_HEADER_LEN + 6],
            bytes[VECTOR_INDEX_HEADER_LEN + 7],
        ]))
        .unwrap();
        let doc_id_len =
            u16::from_le_bytes([bytes[record_offset + 2], bytes[record_offset + 3]]) as usize;
        let doc_id_offset = record_offset + 4;
        if doc_id_len > 0 {
            bytes[doc_id_offset] = 0xFF;
        }
        assert!(validate_vector_index_layout(&bytes).is_err());
    }

    #[test]
    fn test_new_index() {
        let index = InMemoryVectorIndex::new(384);
        assert!(index.is_empty());
        assert_eq!(index.dimension(), 384);
    }

    #[test]
    fn test_add_and_len() {
        let mut index = InMemoryVectorIndex::new(4);
        assert_eq!(index.len(), 0);

        let mut v1 = vec![1.0, 0.0, 0.0, 0.0];
        l2_normalize(&mut v1);
        index.add("doc1".to_string(), "tweet", v1);

        assert_eq!(index.len(), 1);
        assert!(!index.is_empty());
    }

    #[test]
    fn test_search_empty() {
        let index = InMemoryVectorIndex::new(4);
        let query = vec![1.0, 0.0, 0.0, 0.0];
        let results = index.search_top_k(&query, 10, None);
        assert!(results.is_empty());
    }

    #[test]
    fn test_search_basic() {
        let mut index = InMemoryVectorIndex::new(4);

        // Add some test vectors
        let mut v1 = vec![1.0, 0.0, 0.0, 0.0];
        let mut v2 = vec![0.9, 0.1, 0.0, 0.0];
        let mut v3 = vec![0.0, 1.0, 0.0, 0.0];

        l2_normalize(&mut v1);
        l2_normalize(&mut v2);
        l2_normalize(&mut v3);

        index.add("doc1".to_string(), "tweet", v1.clone());
        index.add("doc2".to_string(), "tweet", v2);
        index.add("doc3".to_string(), "like", v3);

        // Search with query similar to v1
        let results = index.search_top_k(&v1, 2, None);

        assert_eq!(results.len(), 2);
        // doc1 should be first (exact match)
        assert_eq!(results[0].doc_id, "doc1");
        assert!((results[0].score - 1.0).abs() < 0.001);
        // doc2 should be second (similar)
        assert_eq!(results[1].doc_id, "doc2");
    }

    #[test]
    fn test_search_with_type_filter() {
        let mut index = InMemoryVectorIndex::new(4);

        let mut v1 = vec![1.0, 0.0, 0.0, 0.0];
        let mut v2 = vec![0.9, 0.1, 0.0, 0.0];
        let mut v3 = vec![0.8, 0.2, 0.0, 0.0];

        l2_normalize(&mut v1);
        l2_normalize(&mut v2);
        l2_normalize(&mut v3);

        index.add("doc1".to_string(), "tweet", v1.clone());
        index.add("doc2".to_string(), "like", v2);
        index.add("doc3".to_string(), "dm", v3);

        // Search only tweets
        let results = index.search_top_k(&v1, 10, Some(&["tweet"]));
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].doc_id, "doc1");

        // Search tweets and likes
        let results = index.search_top_k(&v1, 10, Some(&["tweet", "like"]));
        assert_eq!(results.len(), 2);
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_search_limit() {
        let mut index = InMemoryVectorIndex::new(4);

        // Add 10 vectors
        for i in 0..10 {
            let mut v = vec![1.0, (i as f32) / 10.0, 0.0, 0.0];
            l2_normalize(&mut v);
            index.add(format!("doc{i}"), "tweet", v);
        }

        let query = vec![1.0, 0.0, 0.0, 0.0];
        let results = index.search_top_k(&query, 3, None);
        assert_eq!(results.len(), 3);
    }

    #[test]
    fn test_search_deterministic() {
        let mut index = InMemoryVectorIndex::new(8);

        // Add vectors with varying similarities
        for i in 0..20 {
            index.add(format!("doc{i}"), "tweet", create_test_vector(i, 8));
        }

        let query = create_test_vector(100, 8);

        // Run search multiple times
        let results1 = index.search_top_k(&query, 5, None);
        let results2 = index.search_top_k(&query, 5, None);
        let results3 = index.search_top_k(&query, 5, None);

        // Results should be identical
        for i in 0..5 {
            assert_eq!(results1[i].doc_id, results2[i].doc_id);
            assert_eq!(results2[i].doc_id, results3[i].doc_id);
        }
    }

    #[test]
    fn test_search_deterministic_with_same_id_types() {
        let mut index = InMemoryVectorIndex::new(4);
        let mut v = vec![1.0, 0.0, 0.0, 0.0];
        l2_normalize(&mut v);

        index.add("same".to_string(), "tweet", v.clone());
        index.add("same".to_string(), "like", v.clone());

        let results = index.search_top_k(&v, 2, None);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].doc_id, "same");
        assert_eq!(results[1].doc_id, "same");
        assert_eq!(results[0].doc_type, "like");
        assert_eq!(results[1].doc_type, "tweet");
    }

    #[test]
    fn test_search_scores_descending() {
        let mut index = InMemoryVectorIndex::new(4);

        let mut v1 = vec![1.0, 0.0, 0.0, 0.0];
        let mut v2 = vec![0.7, 0.3, 0.0, 0.0];
        let mut v3 = vec![0.5, 0.5, 0.0, 0.0];

        l2_normalize(&mut v1);
        l2_normalize(&mut v2);
        l2_normalize(&mut v3);

        index.add("doc1".to_string(), "tweet", v1.clone());
        index.add("doc2".to_string(), "tweet", v2);
        index.add("doc3".to_string(), "tweet", v3);

        let results = index.search_top_k(&v1, 10, None);

        // Verify scores are in descending order
        for i in 1..results.len() {
            assert!(
                results[i - 1].score >= results[i].score,
                "Results not sorted by score"
            );
        }
    }

    #[test]
    fn test_zero_k() {
        let mut index = InMemoryVectorIndex::new(4);
        let mut v = vec![1.0, 0.0, 0.0, 0.0];
        l2_normalize(&mut v);
        index.add("doc1".to_string(), "tweet", v.clone());

        let results = index.search_top_k(&v, 0, None);
        assert!(results.is_empty());
    }

    #[test]
    fn test_dimension_mismatch() {
        let mut index = InMemoryVectorIndex::new(4);
        let mut v = vec![1.0, 0.0, 0.0, 0.0];
        l2_normalize(&mut v);
        index.add("doc1".to_string(), "tweet", v);

        // Query with wrong dimension
        let wrong_query = vec![1.0, 0.0, 0.0, 0.0, 0.0]; // 5 dimensions
        let results = index.search_top_k(&wrong_query, 10, None);
        assert!(results.is_empty());
    }

    // Tests for doc_type encoding
    #[test]
    fn test_encode_doc_type() {
        assert_eq!(encode_doc_type("tweet"), Some(0));
        assert_eq!(encode_doc_type("like"), Some(1));
        assert_eq!(encode_doc_type("dm"), Some(2));
        assert_eq!(encode_doc_type("grok"), Some(3));
        assert_eq!(encode_doc_type("bookmark"), Some(4));
        assert_eq!(encode_doc_type("unknown"), None);
    }

    #[test]
    fn test_decode_doc_type() {
        assert_eq!(decode_doc_type(0), Some("tweet"));
        assert_eq!(decode_doc_type(1), Some("like"));
        assert_eq!(decode_doc_type(2), Some("dm"));
        assert_eq!(decode_doc_type(3), Some("grok"));
        assert_eq!(decode_doc_type(4), Some("bookmark"));
        assert_eq!(decode_doc_type(5), None);
    }

    #[test]
    fn test_doc_type_roundtrip() {
        for doc_type in &["tweet", "like", "dm", "grok", "bookmark"] {
            let encoded = encode_doc_type(doc_type).unwrap();
            let decoded = decode_doc_type(encoded).unwrap();
            assert_eq!(*doc_type, decoded);
        }
    }

    // Tests for write_vector_index
    #[test]
    fn streamed_cache_orders_chunks_and_preserves_the_previous_file_on_error() -> Result<()> {
        let storage = Storage::open_memory()?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join(VECTOR_INDEX_FILENAME);
        storage.store_embedding("é", "tweet", &[1.0, 0.0], None)?;
        // Physical insertion order must not determine chunk order on disk.
        storage
            .connection()
            .execute("UPDATE embeddings SET chunk_index=1 WHERE doc_id='é'", [])?;
        storage.store_embedding("é", "tweet", &[0.0, 1.0], None)?;
        storage.store_embedding("é", "like", &[1.0, 1.0], None)?;
        let stats = write_vector_index(dir.path(), &storage)?;
        let bytes = std::fs::read(&path)?;
        assert_eq!(stats.file_size, u64::try_from(bytes.len())?);
        assert_eq!(stats.record_count, 3);
        validate_vector_index_layout(&bytes)?;
        let record_base = VECTOR_INDEX_HEADER_LEN + 3 * 8;
        let record_len = 4 + "é".len() + 4;
        for (index, (code, expected)) in [
            (0, [0_u8, 0, 0, 60]),
            (0, [0, 60, 0, 0]),
            (1, [0, 60, 0, 60]),
        ]
        .into_iter()
        .enumerate()
        {
            let offset_pos = VECTOR_INDEX_HEADER_LEN + 8 * index;
            let offset = usize::try_from(u64::from_le_bytes(
                bytes[offset_pos..offset_pos + 8].try_into()?,
            ))?;
            assert_eq!(offset, record_base + index * record_len);
            assert_eq!(bytes[offset], code);
            assert_eq!(
                &bytes[offset + record_len - 4..offset + record_len],
                &expected
            );
        }
        storage.store_embedding("z", "bookmark", &[0.0], None)?;
        assert!(write_vector_index(dir.path(), &storage).is_err());
        assert_eq!(std::fs::read(&path)?, bytes);
        assert_eq!(std::fs::read_dir(dir.path())?.count(), 1);
        Ok(())
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_write_vector_index_empty() {
        let storage = Storage::open_memory().unwrap();
        let temp_dir = tempfile::tempdir().unwrap();

        let stats = write_vector_index(temp_dir.path(), &storage).unwrap();
        assert_eq!(stats.record_count, 0);
        assert_eq!(stats.file_size, 0);

        // No file should be created for empty index
        assert!(!temp_dir.path().join(VECTOR_INDEX_FILENAME).exists());
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_write_vector_index_single_embedding() {
        let storage = Storage::open_memory().unwrap();
        let temp_dir = tempfile::tempdir().unwrap();

        // Store a single embedding
        let embedding: Vec<f32> = (0..384).map(|i| i as f32 / 384.0).collect();
        storage
            .store_embedding("doc1", "tweet", &embedding, None)
            .unwrap();

        let stats = write_vector_index(temp_dir.path(), &storage).unwrap();
        assert_eq!(stats.record_count, 1);
        assert!(stats.file_size > 0);

        // File should exist and pass validation
        let file_path = temp_dir.path().join(VECTOR_INDEX_FILENAME);
        assert!(file_path.exists());

        let bytes = std::fs::read(&file_path).unwrap();
        validate_vector_index_layout(&bytes).unwrap();
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn test_write_vector_index_deterministic_ordering() {
        let storage = Storage::open_memory().unwrap();
        let temp_dir = tempfile::tempdir().unwrap();

        // Store embeddings in non-sorted order
        let embedding: Vec<f32> = (0..384).map(|i| i as f32 / 384.0).collect();
        storage
            .store_embedding("z_doc", "dm", &embedding, None)
            .unwrap();
        storage
            .store_embedding("a_doc", "tweet", &embedding, None)
            .unwrap();
        storage
            .store_embedding("m_doc", "like", &embedding, None)
            .unwrap();

        write_vector_index(temp_dir.path(), &storage).unwrap();

        let file_path = temp_dir.path().join(VECTOR_INDEX_FILENAME);
        let bytes = std::fs::read(&file_path).unwrap();

        // Parse and verify ordering: should be sorted by doc_type (tweet=0, like=1, dm=2)
        // then by doc_id within each type
        let header = parse_vector_index_header(&bytes).unwrap();
        assert_eq!(header.record_count, 3);

        // Read first record's doc_type (should be tweet = 0)
        let first_offset = u64::from_le_bytes(
            bytes[VECTOR_INDEX_HEADER_LEN..VECTOR_INDEX_HEADER_LEN + 8]
                .try_into()
                .unwrap(),
        ) as usize;
        assert_eq!(bytes[first_offset], 0); // tweet

        // Second record should be like = 1
        let second_offset = u64::from_le_bytes(
            bytes[VECTOR_INDEX_HEADER_LEN + 8..VECTOR_INDEX_HEADER_LEN + 16]
                .try_into()
                .unwrap(),
        ) as usize;
        assert_eq!(bytes[second_offset], 1); // like

        // Third record should be dm = 2
        let third_offset = u64::from_le_bytes(
            bytes[VECTOR_INDEX_HEADER_LEN + 16..VECTOR_INDEX_HEADER_LEN + 24]
                .try_into()
                .unwrap(),
        ) as usize;
        assert_eq!(bytes[third_offset], 2); // dm
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_write_vector_index_multiple_runs_identical() {
        let storage = Storage::open_memory().unwrap();
        let temp_dir1 = tempfile::tempdir().unwrap();
        let temp_dir2 = tempfile::tempdir().unwrap();

        // Store some embeddings
        let embedding: Vec<f32> = (0..384).map(|i| i as f32 / 384.0).collect();
        storage
            .store_embedding("doc1", "tweet", &embedding, None)
            .unwrap();
        storage
            .store_embedding("doc2", "like", &embedding, None)
            .unwrap();

        // Write twice
        write_vector_index(temp_dir1.path(), &storage).unwrap();
        write_vector_index(temp_dir2.path(), &storage).unwrap();

        // Files should be byte-for-byte identical
        let bytes1 = std::fs::read(temp_dir1.path().join(VECTOR_INDEX_FILENAME)).unwrap();
        let bytes2 = std::fs::read(temp_dir2.path().join(VECTOR_INDEX_FILENAME)).unwrap();
        assert_eq!(
            bytes1, bytes2,
            "Multiple writes should produce identical output"
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_write_vector_index_header_values() {
        let storage = Storage::open_memory().unwrap();
        let temp_dir = tempfile::tempdir().unwrap();

        // Store embeddings with dimension 384
        let embedding: Vec<f32> = (0..384).map(|i| i as f32 / 384.0).collect();
        storage
            .store_embedding("doc1", "tweet", &embedding, None)
            .unwrap();
        storage
            .store_embedding("doc2", "tweet", &embedding, None)
            .unwrap();

        write_vector_index(temp_dir.path(), &storage).unwrap();

        let bytes = std::fs::read(temp_dir.path().join(VECTOR_INDEX_FILENAME)).unwrap();
        let header = parse_vector_index_header(&bytes).unwrap();

        assert_eq!(header.version, VECTOR_INDEX_VERSION);
        assert_eq!(header.doc_type_encoding, VECTOR_INDEX_DOC_TYPE_ENCODING);
        assert_eq!(header.dimension, 384);
        assert_eq!(header.record_count, 2);
        assert_eq!(header.offsets_start, VECTOR_INDEX_HEADER_LEN as u64);
    }

    // Tests for load_from_file (reader)
    #[test]
    fn test_load_from_file_nonexistent() {
        let temp_dir = tempfile::tempdir().unwrap();
        let result = InMemoryVectorIndex::load_from_file(temp_dir.path()).unwrap();
        assert!(result.is_none(), "Should return None for missing file");
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_load_from_file_roundtrip() {
        let storage = Storage::open_memory().unwrap();
        let temp_dir = tempfile::tempdir().unwrap();

        // Store some embeddings with different types
        let embedding1: Vec<f32> = (0..384).map(|i| i as f32 / 384.0).collect();
        let embedding2: Vec<f32> = (0..384).map(|i| (384 - i) as f32 / 384.0).collect();
        storage
            .store_embedding("doc1", "tweet", &embedding1, None)
            .unwrap();
        storage
            .store_embedding("doc2", "like", &embedding2, None)
            .unwrap();

        // Write to file
        let stats = write_vector_index(temp_dir.path(), &storage).unwrap();
        assert_eq!(stats.record_count, 2);

        // Load from file
        let index = InMemoryVectorIndex::load_from_file(temp_dir.path())
            .unwrap()
            .expect("Should load successfully");

        assert_eq!(index.len(), 2);
        assert_eq!(index.dimension(), 384);
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_load_from_file_matches_storage() {
        let storage = Storage::open_memory().unwrap();
        let temp_dir = tempfile::tempdir().unwrap();

        // Store embeddings
        let embedding: Vec<f32> = (0..384).map(|i| i as f32 / 384.0).collect();
        storage
            .store_embedding("doc1", "tweet", &embedding, None)
            .unwrap();

        // Write to file
        write_vector_index(temp_dir.path(), &storage).unwrap();

        // Load from both sources
        let from_file = InMemoryVectorIndex::load_from_file(temp_dir.path())
            .unwrap()
            .expect("Should load from file");
        let from_storage = InMemoryVectorIndex::load_from_storage(&storage).unwrap();

        // Should have same data
        assert_eq!(from_file.len(), from_storage.len());
        assert_eq!(from_file.dimension(), from_storage.dimension());

        // Search should return same results
        let query: Vec<f32> = (0..384).map(|i| i as f32 / 384.0).collect();
        let results_file = from_file.search_top_k(&query, 10, None);
        let results_storage = from_storage.search_top_k(&query, 10, None);

        assert_eq!(results_file.len(), results_storage.len());
        for (rf, rs) in results_file.iter().zip(results_storage.iter()) {
            assert_eq!(rf.doc_id, rs.doc_id);
            assert_eq!(rf.doc_type, rs.doc_type);
            // Scores should be very close (F16 precision loss is minimal)
            assert!(
                (rf.score - rs.score).abs() < 0.001,
                "Scores differ: {} vs {}",
                rf.score,
                rs.score
            );
        }
    }

    #[test]
    fn test_load_from_file_invalid_magic() {
        let temp_dir = tempfile::tempdir().unwrap();
        let file_path = temp_dir.path().join(VECTOR_INDEX_FILENAME);

        // Write invalid file
        let mut bytes = vec![0u8; 100];
        bytes[0..4].copy_from_slice(b"XXXX"); // Wrong magic
        std::fs::write(&file_path, &bytes).unwrap();

        // Should return None (fall back to DB)
        let result = InMemoryVectorIndex::load_from_file(temp_dir.path()).unwrap();
        assert!(result.is_none(), "Should return None for invalid magic");
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_load_from_file_or_storage_prefers_current_file() {
        let storage = Storage::open_memory().unwrap();
        let temp_dir = tempfile::tempdir().unwrap();

        // Store embeddings in both
        let embedding: Vec<f32> = (0..384).map(|i| i as f32 / 384.0).collect();
        storage
            .store_embedding("doc1", "tweet", &embedding, None)
            .unwrap();

        // Write to file
        write_vector_index(temp_dir.path(), &storage).unwrap();
        let current = VectorIndex::load_from_file_or_storage(temp_dir.path(), &storage).unwrap();
        assert!(matches!(current, VectorIndex::Mmap(_)));
        assert_eq!(current.len(), 1);

        // Add more to storage (file is now stale)
        storage
            .store_embedding("doc2", "like", &embedding, None)
            .unwrap();

        // A successful write invalidates the old cache immediately.
        let index = VectorIndex::load_from_file_or_storage(temp_dir.path(), &storage).unwrap();

        assert!(matches!(index, VectorIndex::InMemory(_)));
        assert_eq!(index.len(), 2, "Should load the current SQLite generation");
    }

    #[test]
    fn test_same_size_slot_replacement_rejects_old_cache() -> Result<()> {
        for slot in ["default", "fast", "quality"] {
            let storage = Storage::open_memory()?;
            let directory = tempfile::tempdir()?;
            let filename = vector_index_filename(slot)?;
            storage.store_embedding_with_model("post", "tweet", &[1.0, 0.0], None, slot)?;
            storage.set_embedding_model(slot, "old-model")?;
            write_vector_index_named(directory.path(), &storage, filename, Some(slot))?;
            let old_bytes = std::fs::read(directory.path().join(filename))?;
            assert!(
                VectorIndex::load_current_named(directory.path(), &storage, filename, slot)?
                    .is_some()
            );

            let stage = storage.stage_embedding_slot(slot, false)?;
            stage
                .storage()
                .store_embedding_with_model("post", "tweet", &[0.0, 1.0], None, slot)?;
            storage.publish_embedding_slot(stage, slot, "new-model")?;
            // Simulate a failed/interrupted cache write: the old file survives,
            // with identical record count and dimensions.
            assert!(
                VectorIndex::load_current_named(directory.path(), &storage, filename, slot)?
                    .is_none()
            );
            let current =
                VectorIndex::load_from_file_or_storage_for_model(directory.path(), &storage, slot)?;
            assert!(matches!(current, VectorIndex::InMemory(_)));
            assert_eq!(current.search_top_k(&[0.0, 1.0], 1, None)[0].score, 1.0);

            write_vector_index_named(directory.path(), &storage, filename, Some(slot))?;
            let current =
                VectorIndex::load_current_named(directory.path(), &storage, filename, slot)?
                    .expect("rebuilt cache is current");
            assert!(matches!(current, VectorIndex::Mmap(_)));
            assert_eq!(current.search_top_k(&[0.0, 1.0], 1, None)[0].score, 1.0);

            // A delayed earlier writer must not make its older file current.
            drop(current);
            std::fs::write(directory.path().join(filename), old_bytes)?;
            assert!(
                VectorIndex::load_current_named(directory.path(), &storage, filename, slot)?
                    .is_none()
            );
        }
        Ok(())
    }

    #[test]
    fn test_cache_from_previous_database_is_never_reused() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let previous = Storage::open_memory()?;
        previous.store_embedding("post", "tweet", &[1.0, 0.0], None)?;
        write_vector_index(directory.path(), &previous)?;

        let replacement = Storage::open_memory()?;
        replacement.store_embedding("post", "tweet", &[0.0, 1.0], None)?;
        let index = VectorIndex::load_from_file_or_storage(directory.path(), &replacement)?;
        assert!(matches!(index, VectorIndex::InMemory(_)));
        assert_eq!(index.search_top_k(&[0.0, 1.0], 1, None)[0].score, 1.0);
        Ok(())
    }

    #[test]
    fn test_other_slot_updates_leave_current_cache_usable() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let storage = Storage::open_memory()?;
        storage.store_embedding("post", "tweet", &[1.0, 0.0], None)?;
        write_vector_index(directory.path(), &storage)?;
        storage.store_embedding_with_model("post", "tweet", &[0.0, 1.0], None, "fast")?;
        let current = VectorIndex::load_from_file_or_storage(directory.path(), &storage)?;
        assert!(matches!(current, VectorIndex::Mmap(_)));
        assert_eq!(current.search_top_k(&[1.0, 0.0], 1, None)[0].score, 1.0);
        Ok(())
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_load_from_file_or_storage_falls_back() {
        let storage = Storage::open_memory().unwrap();
        let temp_dir = tempfile::tempdir().unwrap();

        // Store embedding but don't write file
        let embedding: Vec<f32> = (0..384).map(|i| i as f32 / 384.0).collect();
        storage
            .store_embedding("doc1", "tweet", &embedding, None)
            .unwrap();

        // load_from_file_or_storage should fall back to storage
        let index = VectorIndex::load_from_file_or_storage(temp_dir.path(), &storage).unwrap();

        assert_eq!(index.len(), 1, "Should fall back to storage");
    }

    // ========================================================================
    // xf-70: Vector index regression tests
    // ========================================================================

    #[test]
    fn test_load_from_file_truncated_header() {
        let temp_dir = tempfile::tempdir().unwrap();
        let file_path = temp_dir.path().join(VECTOR_INDEX_FILENAME);

        // Write truncated header (only 16 bytes instead of 64)
        let mut bytes = vec![0u8; 16];
        bytes[0..4].copy_from_slice(&VECTOR_INDEX_MAGIC);
        bytes[4..6].copy_from_slice(&VECTOR_INDEX_VERSION.to_le_bytes());
        std::fs::write(&file_path, &bytes).unwrap();

        // Should return None (invalid file)
        let result = InMemoryVectorIndex::load_from_file(temp_dir.path()).unwrap();
        assert!(result.is_none(), "Should return None for truncated header");
    }

    #[test]
    fn test_load_from_file_version_mismatch() {
        let temp_dir = tempfile::tempdir().unwrap();
        let file_path = temp_dir.path().join(VECTOR_INDEX_FILENAME);

        // Write header with wrong version (99 instead of 2)
        let mut bytes = vec![0u8; 100];
        bytes[0..4].copy_from_slice(&VECTOR_INDEX_MAGIC);
        bytes[4..6].copy_from_slice(&99u16.to_le_bytes()); // Wrong version
        bytes[6] = VECTOR_INDEX_DOC_TYPE_ENCODING;
        bytes[7] = 0; // padding
        bytes[8..12].copy_from_slice(&384u32.to_le_bytes()); // dimension
        bytes[12..20].copy_from_slice(&0u64.to_le_bytes()); // record_count
        bytes[20..28].copy_from_slice(&32u64.to_le_bytes()); // offset_table_offset
        bytes[28..32].copy_from_slice(&[0u8; 4]); // reserved
        std::fs::write(&file_path, &bytes).unwrap();

        // Should return None (unsupported version)
        let result = InMemoryVectorIndex::load_from_file(temp_dir.path()).unwrap();
        assert!(result.is_none(), "Should return None for version mismatch");
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_load_from_file_truncated_record() {
        let temp_dir = tempfile::tempdir().unwrap();
        let storage = Storage::open_memory().unwrap();

        // Store an embedding
        let embedding: Vec<f32> = (0..384).map(|i| (i as f32) / 384.0).collect();
        storage
            .store_embedding("doc1", "tweet", &embedding, None)
            .unwrap();

        // Write valid file
        write_vector_index(temp_dir.path(), &storage).unwrap();

        // Read and truncate
        let file_path = temp_dir.path().join(VECTOR_INDEX_FILENAME);
        let bytes = std::fs::read(&file_path).unwrap();

        // Truncate mid-record (remove last 100 bytes)
        let truncated = &bytes[..bytes.len().saturating_sub(100)];
        std::fs::write(&file_path, truncated).unwrap();

        // Should return None (truncated record data)
        let result = InMemoryVectorIndex::load_from_file(temp_dir.path()).unwrap();
        assert!(result.is_none(), "Should return None for truncated record");
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_load_from_file_corrupted_offset_table() {
        let temp_dir = tempfile::tempdir().unwrap();
        let storage = Storage::open_memory().unwrap();

        // Store multiple embeddings
        for i in 0..5 {
            let embedding: Vec<f32> = (0..384).map(|j| ((i * 384 + j) as f32) / 1920.0).collect();
            storage
                .store_embedding(&format!("doc{i}"), "tweet", &embedding, None)
                .unwrap();
        }

        // Write valid file
        write_vector_index(temp_dir.path(), &storage).unwrap();

        // Read and corrupt offset table
        let file_path = temp_dir.path().join(VECTOR_INDEX_FILENAME);
        let mut bytes = std::fs::read(&file_path).unwrap();

        // Corrupt offset table entry (set to impossibly large value)
        bytes[VECTOR_INDEX_HEADER_LEN..VECTOR_INDEX_HEADER_LEN + 8]
            .copy_from_slice(&u64::MAX.to_le_bytes());
        std::fs::write(&file_path, &bytes).unwrap();

        // Should return None (corrupted offset)
        let result = InMemoryVectorIndex::load_from_file(temp_dir.path()).unwrap();
        assert!(result.is_none(), "Should return None for corrupted offset");
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_search_isomorphism_file_vs_storage() {
        // Verify that searching the file-loaded index produces identical
        // results to the storage-loaded index
        let storage = Storage::open_memory().unwrap();
        let temp_dir = tempfile::tempdir().unwrap();

        // Create diverse embeddings
        let embeddings: Vec<Vec<f32>> = (0..10)
            .map(|i| {
                (0..384)
                    .map(|j| {
                        // Create somewhat distinct embeddings
                        let base = (i * 100 + j) as f32;
                        f32::midpoint(base.sin(), base.cos())
                    })
                    .collect()
            })
            .collect();

        // Store embeddings with different types
        for (i, emb) in embeddings.iter().enumerate() {
            let doc_type = if i % 3 == 0 {
                "tweet"
            } else if i % 3 == 1 {
                "like"
            } else {
                "dm"
            };
            storage
                .store_embedding(&format!("doc{i}"), doc_type, emb, None)
                .unwrap();
        }

        // Write to file
        write_vector_index(temp_dir.path(), &storage).unwrap();

        // Load both ways
        let file_index = InMemoryVectorIndex::load_from_file(temp_dir.path())
            .unwrap()
            .expect("Should load from file");
        let storage_index = InMemoryVectorIndex::load_from_storage(&storage).unwrap();

        // Use first embedding as query
        let query = &embeddings[0];

        // Search both indices
        let file_results = file_index.search_top_k(query, 5, None);
        let storage_results = storage_index.search_top_k(query, 5, None);

        // Verify isomorphism
        assert_eq!(
            file_results.len(),
            storage_results.len(),
            "Same number of results"
        );

        for (file_r, storage_r) in file_results.iter().zip(storage_results.iter()) {
            assert_eq!(file_r.doc_id, storage_r.doc_id, "Same doc_id");
            assert_eq!(file_r.doc_type, storage_r.doc_type, "Same doc_type");
            // Allow small floating point differences
            let score_diff = (file_r.score - storage_r.score).abs();
            assert!(
                score_diff < 1e-5,
                "Scores should match: {} vs {} (diff: {})",
                file_r.score,
                storage_r.score,
                score_diff
            );
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_search_isomorphism_with_type_filter() {
        // Verify type-filtered searches produce identical results
        let storage = Storage::open_memory().unwrap();
        let temp_dir = tempfile::tempdir().unwrap();

        // Create embeddings
        for i in 0..20 {
            let embedding: Vec<f32> = (0..384).map(|j| ((i * 50 + j) as f32).sin()).collect();
            let doc_type = match i % 4 {
                0 => "tweet",
                1 => "like",
                2 => "dm",
                _ => "grok",
            };
            storage
                .store_embedding(&format!("doc{i}"), doc_type, &embedding, None)
                .unwrap();
        }

        // Write to file
        write_vector_index(temp_dir.path(), &storage).unwrap();

        // Load both ways
        let file_index = InMemoryVectorIndex::load_from_file(temp_dir.path())
            .unwrap()
            .expect("Should load from file");
        let storage_index = InMemoryVectorIndex::load_from_storage(&storage).unwrap();

        // Query embedding
        let query: Vec<f32> = (0..384).map(|j| (j as f32).sin()).collect();

        // Search with type filter
        let filter = ["tweet", "dm"];
        let file_results = file_index.search_top_k(&query, 10, Some(&filter));
        let storage_results = storage_index.search_top_k(&query, 10, Some(&filter));

        // Verify same results
        assert_eq!(file_results.len(), storage_results.len());
        for (f, s) in file_results.iter().zip(storage_results.iter()) {
            assert_eq!(f.doc_id, s.doc_id);
            assert_eq!(f.doc_type, s.doc_type);
            assert!(
                (f.score - s.score).abs() < 1e-5,
                "Score mismatch: {} vs {}",
                f.score,
                s.score
            );
        }

        // Verify only filtered types returned
        for r in &file_results {
            assert!(
                r.doc_type == "tweet" || r.doc_type == "dm",
                "Unexpected type: {}",
                r.doc_type
            );
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn test_search_order_determinism() {
        // Verify search results are deterministic (same order across runs)
        let storage = Storage::open_memory().unwrap();
        let temp_dir = tempfile::tempdir().unwrap();

        // Create embeddings with similar scores to test tie-breaking
        for i in 0..10 {
            let embedding: Vec<f32> = (0..384)
                .map(|j| {
                    if j == 0 {
                        1.0 // All have same first component
                    } else {
                        (i as f32).mul_add(0.001, j as f32 * 0.0001)
                    }
                })
                .collect();
            storage
                .store_embedding(&format!("doc{i}"), "tweet", &embedding, None)
                .unwrap();
        }

        write_vector_index(temp_dir.path(), &storage).unwrap();
        let index = InMemoryVectorIndex::load_from_file(temp_dir.path())
            .unwrap()
            .expect("Should load");

        // Run search multiple times
        let query: Vec<f32> = (0..384).map(|j| if j == 0 { 1.0 } else { 0.0 }).collect();

        let results1 = index.search_top_k(&query, 5, None);
        let results2 = index.search_top_k(&query, 5, None);
        let results3 = index.search_top_k(&query, 5, None);

        // All runs should produce identical results
        for i in 0..results1.len() {
            assert_eq!(results1[i].doc_id, results2[i].doc_id);
            assert_eq!(results1[i].doc_id, results3[i].doc_id);
        }
    }

    #[test]
    fn test_write_and_load_named_index() {
        let storage = Storage::open_memory().unwrap();
        let temp_dir = tempfile::tempdir().unwrap();

        // Store embeddings with model_id "fast"
        let emb = create_test_vector(1, 384);
        storage
            .store_embedding_with_model("doc1", "tweet", &emb, None, "fast")
            .unwrap();
        let emb2 = create_test_vector(2, 384);
        storage
            .store_embedding_with_model("doc2", "tweet", &emb2, None, "fast")
            .unwrap();

        // Write named index
        let stats = write_vector_index_named(
            temp_dir.path(),
            &storage,
            VECTOR_INDEX_FAST_FILENAME,
            Some("fast"),
        )
        .unwrap();
        assert_eq!(stats.record_count, 2);
        assert!(stats.file_size > 0);

        // Load via VectorIndex::load_named
        let loaded = VectorIndex::load_named(temp_dir.path(), VECTOR_INDEX_FAST_FILENAME)
            .unwrap()
            .expect("named index should exist");
        assert_eq!(loaded.len(), 2);
    }

    #[test]
    fn test_named_coexists_with_default() {
        let storage = Storage::open_memory().unwrap();
        let temp_dir = tempfile::tempdir().unwrap();

        // Store "default" embeddings
        let emb = create_test_vector(1, 384);
        storage
            .store_embedding("doc1", "tweet", &emb, None)
            .unwrap();

        // Store "fast" embeddings
        let fast_emb = create_test_vector(2, 384);
        storage
            .store_embedding_with_model("doc1", "tweet", &fast_emb, None, "fast")
            .unwrap();
        storage
            .store_embedding_with_model("doc2", "tweet", &fast_emb, None, "fast")
            .unwrap();

        storage.set_primary_embedding_model_id("default").unwrap();

        // Write both
        let default_stats = write_vector_index(temp_dir.path(), &storage).unwrap();
        let fast_stats = write_vector_index_named(
            temp_dir.path(),
            &storage,
            VECTOR_INDEX_FAST_FILENAME,
            Some("fast"),
        )
        .unwrap();

        // Equal dimensions do not make different model slots interchangeable.
        assert_eq!(default_stats.record_count, 1);
        // Fast only includes fast embeddings
        assert_eq!(fast_stats.record_count, 2);

        // Both files should exist
        assert!(temp_dir.path().join(VECTOR_INDEX_FILENAME).exists());
        assert!(temp_dir.path().join(VECTOR_INDEX_FAST_FILENAME).exists());

        // Load both
        let default_idx = VectorIndex::load_named(temp_dir.path(), VECTOR_INDEX_FILENAME)
            .unwrap()
            .expect("default index should exist");
        let fast_idx = VectorIndex::load_named(temp_dir.path(), VECTOR_INDEX_FAST_FILENAME)
            .unwrap()
            .expect("fast index should exist");

        assert_eq!(default_idx.len(), 1);
        assert_eq!(fast_idx.len(), 2);
    }

    #[test]
    fn test_primary_slot_matches_file_and_sqlite_fallback() -> Result<()> {
        let storage = Storage::open_memory()?;
        let temp_dir = tempfile::tempdir()?;
        for (slot, id, embedding) in [
            ("default", "shared", [1.0, 0.0]),
            ("default", "default-only", [0.0, 1.0]),
            ("fast", "shared", [0.0, 1.0]),
            ("fast", "fast-only", [1.0, 0.0]),
            ("quality", "shared", [-1.0, 0.0]),
            ("quality", "quality-only", [0.0, 1.0]),
        ] {
            storage.store_embedding_with_model(id, "tweet", &embedding, None, slot)?;
        }
        write_primary_vector_index(temp_dir.path(), &storage, "default")?;
        write_vector_index_named(
            temp_dir.path(),
            &storage,
            VECTOR_INDEX_FAST_FILENAME,
            Some("fast"),
        )?;
        let stats = write_primary_vector_index(temp_dir.path(), &storage, "quality")?;
        assert_eq!(stats.record_count, 2);

        let signature = |index: VectorIndex| {
            assert_eq!(index.len(), 2, "other slots must not contribute records");
            index
                .search_top_k(&[1.0, 0.0], 10, None)
                .into_iter()
                .map(|hit| (hit.doc_id, hit.score.to_bits()))
                .collect::<Vec<_>>()
        };
        let from_file = signature(VectorIndex::load_from_file_or_storage(
            temp_dir.path(),
            &storage,
        )?);
        assert_eq!(
            from_file,
            vec![
                ("quality-only".to_string(), 0.0f32.to_bits()),
                ("shared".to_string(), (-1.0f32).to_bits()),
            ]
        );
        assert_eq!(
            from_file,
            signature(VectorIndex::load_from_storage(&storage)?)
        );

        // The default file still exists, but must never shadow a missing quality file.
        let quality_path = temp_dir.path().join(VECTOR_INDEX_QUALITY_FILENAME);
        std::fs::rename(&quality_path, temp_dir.path().join("quality.saved"))?;
        assert_eq!(
            from_file,
            signature(VectorIndex::load_from_file_or_storage(
                temp_dir.path(),
                &storage
            )?)
        );
        std::fs::write(&quality_path, b"corrupt")?;
        assert_eq!(
            from_file,
            signature(VectorIndex::load_from_file_or_storage(
                temp_dir.path(),
                &storage
            )?)
        );
        Ok(())
    }

    #[test]
    fn test_primary_switches_preserve_slot_files_and_model_metadata() -> Result<()> {
        let storage = Storage::open_memory()?;
        let temp_dir = tempfile::tempdir()?;
        storage.store_embedding("shared", "tweet", &[1.0, 0.0], None)?;
        storage.store_embedding_with_model("shared", "tweet", &[-1.0, 0.0], None, "quality")?;
        storage.set_embedding_model("default", "hash-fnv1a-384")?;
        storage.set_embedding_model("quality", "all-MiniLM-L6-v2")?;

        write_primary_vector_index(temp_dir.path(), &storage, "default")?;
        let default_bytes = std::fs::read(temp_dir.path().join(VECTOR_INDEX_FILENAME))?;
        write_primary_vector_index(temp_dir.path(), &storage, "quality")?;
        assert_eq!(
            default_bytes,
            std::fs::read(temp_dir.path().join(VECTOR_INDEX_FILENAME))?,
            "selecting quality must not replace the default slot's file"
        );

        for (slot, expected_score) in [("quality", -1.0f32), ("default", 1.0f32)] {
            write_primary_vector_index(temp_dir.path(), &storage, slot)?;
            assert_eq!(storage.primary_embedding_model_id()?, slot);
            let index = VectorIndex::load_from_file_or_storage(temp_dir.path(), &storage)?;
            let hits = index.search_top_k(&[1.0, 0.0], 10, None);
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].score.to_bits(), expected_score.to_bits());
        }
        // A caller that already selected quality can keep that snapshot even
        // after another operation switches the primary pointer to default.
        let quality =
            VectorIndex::load_from_file_or_storage_for_model(temp_dir.path(), &storage, "quality")?;
        assert_eq!(
            quality.search_top_k(&[1.0, 0.0], 1, None)[0]
                .score
                .to_bits(),
            (-1.0f32).to_bits()
        );
        assert_eq!(
            storage.get_embedding_model("default")?.as_deref(),
            Some("hash-fnv1a-384")
        );
        assert_eq!(
            storage.get_embedding_model("quality")?.as_deref(),
            Some("all-MiniLM-L6-v2")
        );
        Ok(())
    }

    #[test]
    fn test_empty_primary_slot_ignores_stale_canonical_file() -> Result<()> {
        let storage = Storage::open_memory()?;
        let temp_dir = tempfile::tempdir()?;
        storage.store_embedding("old-default", "tweet", &[1.0, 0.0], None)?;
        write_primary_vector_index(temp_dir.path(), &storage, "default")?;
        storage.clear_embeddings()?;
        storage.store_embedding_with_model(
            "quality-only",
            "tweet",
            &[0.0, 1.0],
            None,
            "quality",
        )?;
        write_primary_vector_index(temp_dir.path(), &storage, "quality")?;

        let stats = write_primary_vector_index(temp_dir.path(), &storage, "default")?;
        assert_eq!(stats.record_count, 0);
        assert_eq!(storage.primary_embedding_model_id()?, "default");
        assert!(temp_dir.path().join(VECTOR_INDEX_FILENAME).exists());
        assert!(VectorIndex::load_from_file_or_storage(temp_dir.path(), &storage)?.is_empty());
        assert!(VectorIndex::load_from_storage(&storage)?.is_empty());
        Ok(())
    }

    #[test]
    fn test_failed_primary_publication_preserves_selection() -> Result<()> {
        let storage = Storage::open_memory()?;
        let temp_dir = tempfile::tempdir()?;
        storage.store_embedding("default-doc", "tweet", &[1.0, 0.0], None)?;
        storage.store_embedding_with_model("quality-doc", "tweet", &[0.0, 1.0], None, "quality")?;
        write_primary_vector_index(temp_dir.path(), &storage, "default")?;

        let missing_directory = temp_dir.path().join("not-created");
        assert!(write_primary_vector_index(&missing_directory, &storage, "quality").is_err());
        assert_eq!(storage.primary_embedding_model_id()?, "default");
        assert!(write_primary_vector_index(temp_dir.path(), &storage, "unsupported").is_err());
        assert_eq!(storage.primary_embedding_model_id()?, "default");
        Ok(())
    }

    #[test]
    fn test_named_writer_enforces_canonical_slots_and_scopes_none() -> Result<()> {
        let storage = Storage::open_memory()?;
        let temp_dir = tempfile::tempdir()?;
        storage.store_embedding("default-doc", "tweet", &[1.0, 0.0], None)?;
        storage.store_embedding_with_model("quality-doc", "tweet", &[0.0, 1.0], None, "quality")?;
        write_primary_vector_index(temp_dir.path(), &storage, "default")?;
        let default_path = temp_dir.path().join(VECTOR_INDEX_FILENAME);
        let default_bytes = std::fs::read(&default_path)?;

        for (filename, slot) in [
            (VECTOR_INDEX_FILENAME, "quality"),
            (VECTOR_INDEX_FAST_FILENAME, "default"),
            (VECTOR_INDEX_QUALITY_FILENAME, "fast"),
            ("./vector.idx", "quality"),
        ] {
            assert!(
                write_vector_index_named(temp_dir.path(), &storage, filename, Some(slot)).is_err()
            );
        }
        assert_eq!(default_bytes, std::fs::read(&default_path)?);
        storage.set_primary_embedding_model_id("quality")?;
        let stats = write_vector_index_named(temp_dir.path(), &storage, "snapshot.idx", None)?;
        assert_eq!(stats.record_count, 1);
        let snapshot = VectorIndex::load_named(temp_dir.path(), "snapshot.idx")?.unwrap();
        assert_eq!(
            snapshot.search_top_k(&[0.0, 1.0], 10, None)[0].doc_id,
            "quality-doc"
        );
        assert!(
            write_vector_index_named(temp_dir.path(), &storage, VECTOR_INDEX_FILENAME, None)
                .is_err()
        );

        storage.store_embedding_with_model("custom-doc", "tweet", &[1.0, 0.0], None, "custom")?;
        let custom =
            write_vector_index_named(temp_dir.path(), &storage, "custom.idx", Some("custom"))?;
        assert_eq!(custom.record_count, 1);
        assert_eq!(storage.primary_embedding_model_id()?, "quality");
        Ok(())
    }

    #[test]
    fn test_storage_reader_rejects_mixed_dimensions_within_one_slot() -> Result<()> {
        let storage = Storage::open_memory()?;
        storage.store_embedding_with_model("short", "tweet", &[1.0, 0.0], None, "quality")?;
        storage.store_embedding_with_model("long", "tweet", &[1.0, 0.0, 0.0], None, "quality")?;
        assert!(InMemoryVectorIndex::load_from_storage_for_model(&storage, "quality").is_err());
        Ok(())
    }

    #[test]
    fn test_load_named_nonexistent() {
        let temp_dir = tempfile::tempdir().unwrap();
        let result =
            VectorIndex::load_named(temp_dir.path(), VECTOR_INDEX_QUALITY_FILENAME).unwrap();
        assert!(result.is_none());
    }

    #[cfg(feature = "parallel-search")]
    #[test]
    #[allow(clippy::cast_possible_truncation)]
    fn test_in_memory_parallel_search_parity_above_threshold() {
        let dim = 32;
        let mut index = InMemoryVectorIndex::new(dim);
        for i in 0..10_500u32 {
            let doc_type = if i % 3 == 0 { "like" } else { "tweet" };
            index.add(
                format!("doc-{i:05}"),
                doc_type,
                create_test_vector(i + 1, dim),
            );
        }

        let query = create_test_vector(42, dim);
        let seq = index.search_top_k(&query, 25, None);
        let par = index.search_top_k_parallel(&query, 25, None);
        assert_eq!(seq.len(), 25);
        assert_eq!(par.len(), 25);
        for (a, b) in seq.iter().zip(par.iter()) {
            assert_eq!(a.doc_id, b.doc_id);
            assert_eq!(a.doc_type, b.doc_type);
            assert!((a.score - b.score).abs() < 1e-6);
        }

        // Filtered by doc_type
        let filter = ["like"];
        let seq_filtered = index.search_top_k(&query, 15, Some(&filter));
        let par_filtered = index.search_top_k_parallel(&query, 15, Some(&filter));
        assert_eq!(seq_filtered.len(), 15);
        assert_eq!(par_filtered.len(), 15);
        for (a, b) in seq_filtered.iter().zip(par_filtered.iter()) {
            assert_eq!(a.doc_id, b.doc_id);
            assert_eq!(a.doc_type, "like");
            assert_eq!(b.doc_type, "like");
            assert!((a.score - b.score).abs() < 1e-6);
        }

        // Edge cases above PARALLEL_THRESHOLD
        assert!(index.search_top_k_parallel(&query, 0, None).is_empty());
        assert!(
            index
                .search_top_k_parallel(&[1.0, 0.0], 10, None)
                .is_empty()
        );
    }

    #[cfg(feature = "parallel-search")]
    #[test]
    #[allow(clippy::cast_possible_truncation)]
    fn test_mmap_parallel_search_parity_above_threshold() {
        let dim = 16;
        let temp_dir = tempfile::tempdir().unwrap();
        let file_path = temp_dir.path().join(VECTOR_INDEX_FILENAME);

        let record_count = 10_500usize;
        let offsets_start = VECTOR_INDEX_HEADER_LEN as u64;
        let offsets_len = record_count * 8;
        let records_start = offsets_start + offsets_len as u64;

        let mut offsets: Vec<u64> = Vec::with_capacity(record_count);
        let mut record_bytes: Vec<u8> = Vec::with_capacity(record_count * (16 + dim * 2));
        let mut current_offset = records_start;

        let tweet_code = encode_doc_type("tweet").unwrap();
        let like_code = encode_doc_type("like").unwrap();

        for i in 0..record_count {
            offsets.push(current_offset);
            let doc_id = format!("doc-{i:05}");
            let doc_id_bytes = doc_id.as_bytes();
            let doc_type_code = if i % 4 == 0 { like_code } else { tweet_code };
            record_bytes.push(doc_type_code);
            record_bytes.push(0);
            record_bytes.extend_from_slice(&(doc_id_bytes.len() as u16).to_le_bytes());
            record_bytes.extend_from_slice(doc_id_bytes);

            let vec = create_test_vector((i + 1) as u32, dim);
            for val in vec {
                let f16_bits = half::f16::from_f32(val).to_le_bytes();
                record_bytes.extend_from_slice(&f16_bits);
            }

            current_offset += (4 + doc_id_bytes.len() + dim * 2) as u64;
        }

        let mut bytes = Vec::with_capacity(current_offset as usize);
        bytes.extend_from_slice(&VECTOR_INDEX_MAGIC);
        bytes.extend_from_slice(&VECTOR_INDEX_VERSION.to_le_bytes());
        bytes.push(VECTOR_INDEX_DOC_TYPE_ENCODING);
        bytes.push(0);
        bytes.extend_from_slice(&(dim as u32).to_le_bytes());
        bytes.extend_from_slice(&(record_count as u64).to_le_bytes());
        bytes.extend_from_slice(&offsets_start.to_le_bytes());
        bytes.extend_from_slice(&[0u8; 4]); // reserved header padding
        bytes.extend_from_slice(&[0u8; 32]); // no SQLite generation for this fixture
        assert_eq!(bytes.len(), VECTOR_INDEX_HEADER_LEN);
        for off in offsets {
            bytes.extend_from_slice(&off.to_le_bytes());
        }
        bytes.extend_from_slice(&record_bytes);

        std::fs::write(&file_path, &bytes).unwrap();

        let mmap_idx = MmapVectorIndex::open(&file_path).unwrap();
        let query = create_test_vector(77, dim);

        let seq = mmap_idx.search_top_k(&query, 20, None);
        let par = mmap_idx.search_top_k_parallel(&query, 20, None);
        assert_eq!(seq.len(), 20);
        assert_eq!(par.len(), 20);
        for (a, b) in seq.iter().zip(par.iter()) {
            assert_eq!(a.doc_id, b.doc_id);
            assert_eq!(a.doc_type, b.doc_type);
            assert!((a.score - b.score).abs() < 1e-6);
        }

        // Filtered by doc_type parity
        let filter = ["like"];
        let seq_filtered = mmap_idx.search_top_k(&query, 15, Some(&filter));
        let par_filtered = mmap_idx.search_top_k_parallel(&query, 15, Some(&filter));
        assert_eq!(seq_filtered.len(), 15);
        assert_eq!(par_filtered.len(), 15);
        for (a, b) in seq_filtered.iter().zip(par_filtered.iter()) {
            assert_eq!(a.doc_id, b.doc_id);
            assert_eq!(a.doc_type, "like");
            assert_eq!(b.doc_type, "like");
            assert!((a.score - b.score).abs() < 1e-6);
        }

        // Edge cases above PARALLEL_THRESHOLD
        assert!(mmap_idx.search_top_k_parallel(&query, 0, None).is_empty());
        assert!(
            mmap_idx
                .search_top_k_parallel(&[1.0, 0.0], 10, None)
                .is_empty()
        );

        // Verify VectorIndex::Mmap dispatches cleanly
        let unified = VectorIndex::Mmap(mmap_idx);
        let unified_res = unified.search_top_k(&query, 20, None);
        assert_eq!(unified_res.len(), 20);
        for (a, b) in seq.iter().zip(unified_res.iter()) {
            assert_eq!(a.doc_id, b.doc_id);
            assert_eq!(a.doc_type, b.doc_type);
        }
    }
}
