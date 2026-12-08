//! Token-window scoring for the BERT-family cross-encoder rerankers.

use std::ops::Range;

use ndarray::Array2;
use tokenizers::{Encoding, PaddingDirection, PaddingParams, PostProcessor, Token, Tokenizer};

use super::{RerankerError, RerankerResult};

pub(crate) struct PassageTokenizer {
    tokenizer: Tokenizer,
    max_length: usize,
    content_budget: usize,
    padding: PaddingParams,
}

impl PassageTokenizer {
    pub(crate) fn new(mut tokenizer: Tokenizer, model_limit: usize) -> RerankerResult<Self> {
        let max_length = tokenizer
            .get_truncation()
            .map_or(model_limit, |params| model_limit.min(params.max_length));
        let special_tokens = tokenizer
            .get_post_processor()
            .map_or(0, |processor| processor.added_tokens(true));
        let content_budget = max_length.saturating_sub(special_tokens);
        if content_budget < 2 {
            return Err(RerankerError::InvalidInput(format!(
                "reranker window of {max_length} tokens cannot fit a query and passage"
            )));
        }
        let padding = tokenizer.get_padding().cloned().unwrap_or_default();
        // Capture the native limit before disabling truncation. Otherwise the
        // tokenizer may discard the tail before we can form overlapping windows.
        tokenizer
            .with_truncation(None)
            .map_err(tokenization_error)?;
        tokenizer.with_padding(None);
        Ok(Self {
            tokenizer,
            max_length,
            content_budget,
            padding,
        })
    }

    pub(crate) const fn max_length(&self) -> usize {
        self.max_length
    }

    pub(crate) fn score(
        &self,
        query: &str,
        documents: &[&str],
        batch_size: usize,
        mut infer: impl FnMut(&[Encoding]) -> RerankerResult<Vec<f32>>,
    ) -> RerankerResult<Vec<f32>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let query = self
            .tokenizer
            .encode_fast(query, false)
            .map_err(tokenization_error)?;
        let mut scores = vec![f32::NEG_INFINITY; documents.len()];
        let mut batch = Vec::with_capacity(batch_size);
        let mut owners = Vec::with_capacity(batch_size);
        let mut flush =
            |batch: &mut Vec<Encoding>, owners: &mut Vec<usize>| -> RerankerResult<()> {
                let values = infer(batch)?;
                if values.len() != owners.len() || values.iter().any(|value| !value.is_finite()) {
                    return Err(RerankerError::RerankFailed("invalid passage scores".into()));
                }
                for (doc, score) in owners.drain(..).zip(values) {
                    scores[doc] = scores[doc].max(score);
                }
                batch.clear();
                Ok(())
            };

        for (doc, text) in documents.iter().enumerate() {
            let document = self
                .tokenizer
                .encode_fast(*text, false)
                .map_err(tokenization_error)?;
            // Keep every query token for pairs that fit. For overlong queries,
            // reserve up to half the window for evidence from this document.
            let query_len = query.len().min(
                self.content_budget
                    .saturating_sub(document.len())
                    .max(self.content_budget / 2),
            );
            let query_window = token_window(&query, 0..query_len, 0);
            let width = self.content_budget - query_len;
            let mut start = 0;
            loop {
                let end = (start + width).min(document.len());
                let passage = token_window(&document, start..end, 1);
                let pair = self
                    .tokenizer
                    .post_process(query_window.clone(), Some(passage), true)
                    .map_err(tokenization_error)?;
                batch.push(pair);
                owners.push(doc);
                if batch.len() == batch_size {
                    flush(&mut batch, &mut owners)?;
                }
                if end == document.len() {
                    break;
                }
                start = end - width / 5;
            }
        }
        if !batch.is_empty() {
            flush(&mut batch, &mut owners)?;
        }
        Ok(scores)
    }

    /// Construct ONNX inputs using the tokenizer's padding ID and direction.
    pub(crate) fn inputs(&self, pairs: &[Encoding]) -> [Array2<i64>; 3] {
        let width = pairs.iter().map(Encoding::len).max().unwrap_or(0);
        let shape = (pairs.len(), width);
        let mut ids = Array2::from_elem(shape, i64::from(self.padding.pad_id));
        let mut mask = Array2::zeros(shape);
        let mut types = Array2::from_elem(shape, i64::from(self.padding.pad_type_id));
        for (row, pair) in pairs.iter().enumerate() {
            let start = match self.padding.direction {
                PaddingDirection::Left => width - pair.len(),
                PaddingDirection::Right => 0,
            };
            for (i, token) in pair.get_ids().iter().enumerate() {
                let at = (row, start + i);
                ids[at] = i64::from(*token);
                mask[at] = i64::from(pair.get_attention_mask()[i]);
                types[at] = i64::from(pair.get_type_ids()[i]);
            }
        }
        [ids, mask, types]
    }
}

fn token_window(encoding: &Encoding, range: Range<usize>, type_id: u32) -> Encoding {
    let tokens = range
        .map(|i| Token {
            id: encoding.get_ids()[i],
            value: encoding.get_tokens()[i].clone(),
            offsets: encoding.get_offsets()[i],
        })
        .collect();
    Encoding::from_tokens(tokens, type_id)
}

fn tokenization_error(error: tokenizers::Error) -> RerankerError {
    RerankerError::Internal(format!("reranker tokenization failed: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::TruncationParams;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;
    use tokenizers::processors::bert::BertProcessing;

    fn tokenizer() -> Tokenizer {
        let vocab = ["[UNK]", "[CLS]", "[SEP]", "query", "雪", "tail", "match"]
            .iter()
            .enumerate()
            .map(|(i, token)| ((*token).to_string(), u32::try_from(i).unwrap()))
            .collect();
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("[UNK]".into())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));
        tokenizer.with_post_processor(Some(BertProcessing::new(
            ("[SEP]".into(), 2),
            ("[CLS]".into(), 1),
        )));
        tokenizer
    }

    #[test]
    fn overlapping_passages_recover_tail_matches_in_original_candidate_order() {
        let mut tokenizer = tokenizer();
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: 9,
                ..Default::default()
            }))
            .unwrap();
        let passages = PassageTokenizer::new(tokenizer, 512).unwrap();
        assert_eq!(passages.max_length(), 9);
        // Five document tokens fit. The match straddles the first window boundary.
        let long = "雪 雪 雪 雪 tail match 雪 雪 雪 雪 雪 雪";
        let mut batch_lengths = Vec::new();
        let scores = passages
            .score("query", &["雪", long, "", "tail match"], 2, |pairs| {
                batch_lengths.push(pairs.len());
                Ok(pairs
                    .iter()
                    .map(|p| {
                        assert!(p.len() <= 9);
                        assert_eq!(&p.get_ids()[..3], [1, 3, 2]);
                        assert_eq!(p.get_ids().last(), Some(&2));
                        assert!(p.get_type_ids()[3..].iter().all(|&segment| segment == 1));
                        if p.get_ids().windows(2).any(|w| w == [5, 6]) {
                            -1.0
                        } else {
                            -4.0
                        }
                    })
                    .collect())
            })
            .unwrap();
        assert_eq!(batch_lengths, [2, 2, 2]);
        assert_eq!(scores, [-4.0, -1.0, -4.0, -1.0]);
    }

    #[test]
    fn short_pairs_keep_native_inputs_and_overlong_queries_leave_room_for_the_document() {
        let mut model = tokenizer();
        let native = model.encode(("query", "雪"), true).unwrap();
        model.with_padding(Some(PaddingParams {
            pad_id: 17,
            pad_type_id: 9,
            direction: PaddingDirection::Left,
            ..Default::default()
        }));
        let passages = PassageTokenizer::new(model, 9).unwrap();
        passages
            .score("query", &["雪", "雪 雪"], 2, |pairs| {
                assert_eq!(pairs[0].get_ids(), native.get_ids());
                assert_eq!(pairs[0].get_type_ids(), native.get_type_ids());
                let [ids, mask, types] = passages.inputs(pairs);
                assert_eq!(ids.row(0).to_vec(), [17, 1, 3, 2, 4, 2]);
                assert_eq!(mask.row(0).to_vec(), [0, 1, 1, 1, 1, 1]);
                assert_eq!(types.row(0).to_vec(), [9, 0, 0, 0, 1, 1]);
                Ok(vec![0.0; pairs.len()])
            })
            .unwrap();
        let scores = passages
            .score(
                &"query ".repeat(300),
                &["雪 雪 雪 雪 tail"],
                1,
                |pairs| {
                    let pair = &pairs[0];
                    assert!(pair.len() <= 9);
                    assert!(pair.get_ids().contains(&3));
                    Ok(vec![if pair.get_ids().contains(&5) {
                        1.0
                    } else {
                        0.0
                    }])
                },
            )
            .unwrap();
        assert_eq!(scores, [1.0]);
    }

    #[test]
    fn incomplete_or_nonfinite_later_batches_fail_the_whole_operation() {
        let passages = PassageTokenizer::new(tokenizer(), 9).unwrap();
        for invalid in [vec![], vec![f32::NAN], vec![0.1, 0.2]] {
            let mut calls = 0;
            let result = passages.score("query", &["雪", "tail"], 1, |_| {
                calls += 1;
                Ok(if calls == 1 {
                    vec![1.0]
                } else {
                    invalid.clone()
                })
            });
            assert!(result.is_err());
            assert_eq!(calls, 2);
        }
        assert!(
            passages
                .score("query", &[], 1, |_| panic!("empty input"))
                .unwrap()
                .is_empty()
        );
    }
}
