// SPDX-License-Identifier: Apache-2.0
//! Words into the talker's tokens: the Qwen2 byte-level BPE, built from upstream's `vocab.json` and `merges.txt`.

use std::path::Path;

use anyhow::{anyhow, Result};
use tokenizers::models::bpe::BPE;
use tokenizers::normalizers::unicode::NFC;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{SplitDelimiterBehavior, Tokenizer};

pub const IM_START: u32 = 151_644;
pub const IM_END: u32 = 151_645;
pub const ASSISTANT: u32 = 77_091;
pub const NEWLINE: u32 = 198;
pub const SYSTEM: u32 = 8_948;
pub const USER: u32 = 872;
pub const TTS_PAD: u32 = 151_671;
pub const TTS_BOS: u32 = 151_672;
pub const TTS_EOS: u32 = 151_673;

/// How the text is cut before the merges: contractions, words with the mark before them, single digits, runs of marks,
/// line ends, spaces.
const CUT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Words(Tokenizer);

impl Words {
    pub fn open(dir: &Path) -> Result<Words> {
        let file = |n: &str| dir.join(n).to_string_lossy().into_owned();
        let bad = |e: tokenizers::Error| anyhow!("voice: the tokenizer in {}: {e}", dir.display());
        let bpe = BPE::from_file(&file("vocab.json"), &file("merges.txt")).build().map_err(bad)?;
        let mut t = Tokenizer::new(bpe);
        t.with_normalizer(Some(NFC)).map_err(bad)?;
        let cut = Split::new(SplitPattern::Regex(CUT.into()), SplitDelimiterBehavior::Isolated, false).map_err(bad)?;
        t.with_pre_tokenizer(Some(Sequence::new(vec![cut.into(), ByteLevel::new(false, false, false).into()])));
        t.with_decoder(Some(ByteLevel::default()));
        Ok(Words(t))
    }

    /// The text's own tokens. A control token written out in the text is spelled, never obeyed.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let e = self.0.encode(text, false).map_err(|e| anyhow!("voice: reading the text: {e}"))?;
        Ok(e.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.0.decode(ids, true).map_err(|e| anyhow!("voice: writing the tokens: {e}"))
    }
}
