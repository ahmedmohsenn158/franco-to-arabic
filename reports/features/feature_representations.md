# Feature representations: what we use and why

This document covers the feature-extraction part of the project: converting Egyptian Franco (Arabizi) into Egyptian Arabic script. For each representation it gives what it is, how it is built, why we chose it, and which model uses it. It also defines the experiment that answers the required question: *are character-level features more suitable than word-level ones for this task?*

All representations are fitted on the **training split only**. No external data, pretrained embeddings or pretrained models are used, and every model is trained from scratch.

The measurements below come from `artifacts/features/feature_report.md`, which `scripts/build_features.py` writes. The vocabularies are fitted on the 5,867,638 training segments and measured on the 121,652 `dev_select` segments.

## 1. Rubric coverage

| Rubric item | Representation(s) in this project |
|---|---|
| Character n-grams | **R3**: character 1–4-gram TF-IDF vectors per word |
| Word-level features | **R4**: word tokens with word embeddings; word ids inside **R6** |
| One-hot encoding | **R1**: fixed one-hot character vectors |
| Character / word embeddings, trainable embeddings | **R2** characters, **R4** words, **R5** subwords, **R6** hybrid; all learned from scratch |
| Contextual features | **R7**: BiLSTM / Transformer encoder states and decoder attention; neighbour-word window in R3 |
| Character-to-word combination | **R6**: every character also carries the embedding of the word it belongs to and its position in that word |
| Character vs word investigation | Section 5: the same model trained on characters, subwords (2k, 8k) and words |

## 2. What the data tells us (evidence behind the choices)

**Franco is an open vocabulary at word level.** A single Arabic word is written many ways in Franco. We counted the Franco spellings aligned to each Arabic word, using segments with equal word counts in a 1M-segment training sample:

| Measure | Value |
|---|---|
| Distinct Franco spellings, median over the 200 most frequent Arabic words | 120.5 |
| Spellings of اللي | 1,262 (elly 27,414, ally 9,112, elli 442, lly 367, …) |
| Spellings of عشان | 772 (3shan 9,520 and 3ashan 8,982 are almost equally common) |
| Spellings of كده | 143 (keda 3,942, kda 1,760, kedah 212, …) |

Word vocabularies, using the tokenizer of R4 on the full training split. A word with and without the preceding-space mark counts as two types.

More than half of the Franco word types occur only once. Even 100k words leave more than 11% of dev Franco tokens uncovered.

| Side | Train word types | Singletons | dev OOV tokens | Coverage of dev tokens by the top 10k / 30k / 50k / 100k train words |
|---|---:|---:|---:|---|
| Franco (source) | 4,536,314 | 2,436,551 | 2.02% | 74.5 / 81.8 / 84.9 / 88.6% |
| Egyptian (target) | 1,127,057 | 500,535 | 0.51% | 81.4 / 90.8 / 93.8 / 96.6% |

**At character level the vocabulary is closed.**
- The training data has 446 source symbols and 493 target symbols, the space included.
- 59 source and 76 target characters cover 99.99% of all text.
- Characters never seen in training make up less than 0.0001% of dev characters.

**The mapping is mostly local and character-based, but needs context.** Franco is phonetic: 3→ع, 7→ح, 5→خ, 2→ء/أ, 3'→غ. The same Franco letter can still map to different Arabic letters depending on the word it is in. A final `a`, for example, becomes:
- ه in keda → كده,
- ة in 7aga → حاجة,
- ى in 3ala → على.

Spacing also differs between the two sides. The article and conjunctions attach to the next word (`w enta` → `وانت`, `el` → `الـ`/`ال`). The model must therefore see each character *together with its word and its neighbours*.

**Word alignment is unreliable.**
- Only 30.5% of segments have the same number of words on both sides, and 46.9% are within ±1 word.
- On those equal-count segments, a most-frequent-word dictionary gets 89.5% of words right. That is the ceiling of a pure word-lookup approach.
- Every neural model is therefore a sequence-to-sequence model with attention, not a one-to-one tagger.

**Sequence lengths.**
- Source segments: 128 / 337 / 387 / 512 characters at p50 / p95 / p99 / max.
- The pipeline caps model inputs at 512 source characters. Longer test lines are split into sentences and clauses, then put back together.
- Dev segments are not capped (the longest dev_select line has 3,821 characters). They are evaluated as whole documents, so they go through the same splitting as the test set.

Segment lengths in model units (dev_select, p50 / p95 / p99):

| Units | Source | Target |
|---|---|---|
| Characters | 128 / 340 / 391 | 105 / 280 / 328 |
| Subwords 2k | 48 / 128 / 156 | 40 / 106 / 129 |
| Subwords 8k | 38 / 102 / 127 | 29 / 78 / 96 |
| Words 50k | 25 / 68 / 85 | 21 / 56 / 67 |

## 3. Representations

The tokenizers share one set of special ids: `<pad>`=0, `<s>`=1, `</s>`=2, `<unk>`=3. A model can therefore switch representation through its config alone. `encode` never adds `<s>`/`</s>`; the dataset adds them to the target. Code: `src/franco_to_arabic/features/`.

### R1: Character one-hot encoding (fixed)

**What.** Every character is a one-hot vector of size |V|: 446 dimensions for the source and 493 for the target. `<pad>` is the zero vector. The vectors are fixed and have no trainable parameters (`embeddings.OneHotEmbedding`, `make_embedding("onehot", …)`).

**Why.**
- It is the classical, assumption-free encoding, and the Franco alphabet is small enough for it to be practical.
- It is the **control** for R2. The ablation trains the same M1 model with one-hot inputs and with learned embeddings, so the difference measures what the learned embedding adds.
- Its known weakness is useful to measure. Every pair of characters is equally different, so the model cannot know up front that `e`/`i` or `a`/`3` are often interchangeable in Franco. The encoder must learn that later.

**Used by:** M1 (ablation E1a).

### R2: Trainable character embeddings (main representation)

**What.** Each character id is mapped to a learned dense vector (128–256 dimensions; `nn.Embedding`). The target side is also character-level: the decoder predicts one Arabic character at a time, spaces included (`CharTokenizer`).

**Why.**
- **No out-of-vocabulary problem on either side.** Unseen dev characters are below 0.0001%. Any Franco spelling, including ones never seen in training, can be encoded, and the decoder can write any Arabic word, including ones it has never seen.
- **The training objective matches the metric.** CER is a character edit distance and the model is trained with character cross-entropy. The round trip `decode(encode(target))` is exact for 100% of dev targets, so a perfect model can reach CER 0.
- **Franco is character-phonetic.** Most of the mapping (3→ع, 7→ح, sh→ش) is local at character level, and the embedding can learn that symbols such as `e`/`i` behave alike.
- **The cost is acceptable on our hardware.** Sequences are 5× longer than at word level (p99 387 source characters), but a BiLSTM or Transformer at that length fits easily on an RTX 5090.

**Used by:** M1 (main), M2 (main), and the character decoder of R6.

### R3: Character n-gram TF-IDF word features, with context (baseline B0)

**What.**
- Each Franco word becomes a sparse TF-IDF vector over its character 1–4-grams inside word boundaries (scikit-learn `char_wb`, sublinear tf).
- The vectorizer is fitted on the 1,890,161 training word types that occur at least twice, and keeps the 200,000 most frequent n-grams.
- The **contextual variant** concatenates the vectors of the previous and next word, scaled by 0.5, to form [word | previous | next] (`ngrams.CharNgramWordFeaturizer`).

**Why.**
- **Spelling variants share n-grams.** 3shan, 3ashan and 3'shan share `3s`, `sha`, `han` and `an `. The cosine similarity of their vectors is high, so an unseen spelling can be matched to the nearest known word. This tackles the open vocabulary without a neural network.
- It provides the explicit "character n-gram" and "word-level feature" representations, and a fast, interpretable baseline that runs on CPU in minutes.
- The context window is the non-neural version of contextual features. It lets the baseline choose between candidate translations of an ambiguous word using its neighbours.

**How B0 uses it.**
1. Build a word dictionary (the most frequent Arabic word for each Franco word) from segments with equal word counts.
2. Translate a known word with the dictionary.
3. For an unknown word, take the translation of its nearest known word by n-gram cosine similarity.
4. In the contextual variant, choose among a frequent word's candidate translations with a linear classifier over the [word | previous | next] features.

**Limitations (expected and measured).**
- It needs word alignment, which exists for only 30.5% of segments.
- It cannot merge or split words (`w enta` → `وانت`).
- Its ceiling is the dictionary accuracy of about 89.5% of words.

### R4: Word tokens with trainable word embeddings

**What.**
- Text is split into words (letters, combining marks, digits, `_` and `'`, so `3'shan`, `الـ` and vocalized words stay whole) and single punctuation marks.
- A word that follows a space carries the mark `▁`, as in SentencePiece, so `decode` can restore the spacing exactly.
- Each side keeps its 50,000 most frequent tokens that occur at least twice. Anything else becomes `▁<unk>` or `<unk>`, which keeps the spacing even for unknown words (`WordTokenizer`).
- Embeddings are learned from scratch. The decoder predicts whole Arabic words.

**Why.**
- It is the **direct test of character vs word**: the same M1 model and budget as R2, with only the unit changed.
- Sequences are about 5 times shorter (5.0 characters per token on both sides), which makes training faster and long-range context cheaper.
- A frequent word becomes one decision instead of five or more.

**Expected weakness (measured before training).**
- Only 84.9% of dev Franco tokens are among the 50k most frequent training tokens; 15.1% become `<unk>`. Unknown inputs lose their spelling, which is exactly the information the model needs.
- On the output side, a word model cannot produce a word outside its vocabulary. Even a *perfect* word model scores an **oracle CER of 7.93%** on dev_select, against **0.00%** for characters and subwords. 6.2% of target tokens are outside the vocabulary, and only 35.9% of dev target segments survive the encode→decode round trip unchanged.
- Word level is therefore included as the comparison point that the rubric asks for, not as the expected winner.

**Used by:** M1 (experiment E2).

### R5: Subword (BPE) trainable embeddings

**What.**
- SentencePiece BPE models, one per side, are trained from scratch on a seeded sample of 1,000,000 training segments.
- There are two vocabulary sizes, **2k** and **8k** (`SubwordTokenizer`).
- Settings:
  - `normalization_rule_name=identity`: no NFKC, so the raw target text the TA scores is untouched;
  - `character_coverage=1.0` and `byte_fallback=True`: no unknown output, and even an unseen test character decodes exactly;
  - `split_digits=True` on the **Egyptian side only**, where digits are numbers. On the Franco side digits are letters (3 = ع, 7 = ح, 2 = ء), so the Franco models use `split_digits=False` and `split_by_number=False`, which let digits merge with the letters around them: `3shan` → `▁3shan`, not `▁` `3` `shan`. The first build split them; this was fixed before training.
  - whitespace kept as is (`remove_extra_whitespaces=False`).

**Why.**
- Subwords sit between characters and words. Sequences are shorter than at character level (2.6 source / 2.6 target characters per token at 2k, and 3.3 / 3.6 at 8k), and nothing is out of vocabulary, unlike words.
- Together with R2 and R4 they give a **granularity curve**: characters (~450 symbols) → 2k → 8k → 50k words. The char-vs-word answer then shows the trend, not just two points.
- Frequent Franco chunks such as `3sh`, `elly` and `keda` become single units, which may help the model without the OOV cost of whole words.

**Used by:** M1 (experiment E2), and M2 if it wins E2.

### R6: Character-to-word hybrid (char + word + position-in-word)

**What.**
- The input stays a character sequence, and the decoder stays character-level.
- Each input character is represented by three embeddings, concatenated and projected to the model dimension (`CharWordFeaturizer` + `embeddings.CharWordEmbedding`):
  - the embedding of the character itself;
  - the embedding of the **word it belongs to**, from the R4 source vocabulary. The space before a word belongs to that word, so all three sequences have the same length. An unknown word gets `▁<unk>`.
  - a **BIES tag** embedding for its position in the word: Begin, Inside, End, Single.

**Why.**
- The rubric encourages character-to-word combinations, and this is the version that keeps the advantages of characters:
  - an open input vocabulary;
  - an open output vocabulary;
  - a training loss that matches CER.
- Frequent words get a whole-word identity, so the encoder does not have to rebuild `elly`, `keda` or `3shan` from letters every time. Rare and unseen words fall back to their characters.
- The BIES tags make word boundaries explicit. This matters because the decision for a final `a` (ه / ة / ى) depends on the word, and spacing changes between the two sides (`w enta` → `وانت`).

**Used by:** M1 (experiment E3), and M2 if it helps.

### R7: Contextual features (learned by the encoders)

**What.**
- **M1:** a bidirectional LSTM encoder turns every input unit into a state that summarizes its left and right context.
- **M2:** Transformer self-attention, with sinusoidal positional encodings, does the same with direct access to the whole segment.
- In both models, decoder attention builds a new source-context vector for every output character.
- In B0, R3's neighbour window is the explicit, non-neural counterpart.

**Why.** The character examples in section 2 cannot be solved from the character alone:
- final-`a` → ه / ة / ى;
- `el` attaching to the next word;
- choosing the target's standard spelling (أنا 12,533 vs انا 395 for `ana`).

Contextual encoder features are the standard way to give each position that information. Comparing M1 (recurrent context) with M2 (self-attention context) on the same representation is the "contextual features" experiment.

## 4. Considered and not used

| Option | Why not |
|---|---|
| Byte-level (UTF-8) units | Arabic letters take 2 bytes, so the target would be about twice as long with nothing gained. Character OOV is already about zero, and R5 uses byte fallback for the rare unseen character. |
| Pretrained embeddings or models (word2vec, fastText, AraBERT, …) | External data and pretrained models are not allowed. Every embedding here is learned from the training split. |
| Bag-of-words or one-hot word vectors | They lose word order, and the output must be generated in order. |
| Hand-written Franco→Arabic rules as input features | They are brittle with the vowel ambiguity above. The models learn the mapping from the data (R1, R2). |
| Lowercasing or other extra normalization as features | Already done once, identically for training and test, in preprocessing Module 1 (`normalize.py`). |

## 5. Experiments: character vs word, and the models

All models are trained from scratch on `train_segments.parquet`, under the same budget (hidden size, epochs and decoding are fixed per model family). They are compared on **whole `dev_select` documents** through the test-time pipeline: `preprocess_test_source` → model → `postprocess_document`.
- **Primary metric:** CER. WER and exact match are also reported.
- `dev_final` is scored once at the end, for the chosen system only.

| ID | Model | Representation | Question it answers |
|---|---|---|---|
| B0 | Dictionary + n-gram nearest neighbour (± context classifier) | R3 | How far does word-level lookup with character n-grams go? Does context help? |
| E1a / E1b | M1: BiLSTM encoder + attention LSTM decoder | R1 one-hot vs R2 trainable characters | Does learning the character embedding help? |
| E2 | M1 | R4 words (50k) · R5 subwords (8k, 2k) · R2 characters | **Character vs word** granularity curve, same model and budget |
| E3 | M1 | R6 char + word hybrid | Does adding word identity to characters help? |
| E4 | M2: Transformer encoder-decoder | R2 (and the best of E2/E3) | Recurrent vs self-attention context (R7); second model family |

**Hypothesis**, from the measurements in section 2, to be confirmed or rejected by the results: character-level models (R2, R6) beat word-level (R4) on CER. Subwords fall in between. B0 is the weakest on documents with many unseen spellings.

### Results (filled in after training)

| ID | Representation | dev_select CER | WER | Exact match | Notes |
|---|---|---:|---:|---:|---|
| B0 | R3 char n-grams | — | — | — | |
| B0+ctx | R3 + context | — | — | — | |
| E1a | R1 char one-hot | — | — | — | |
| E1b | R2 char trainable | — | — | — | |
| E2-w | R4 words 50k | — | — | — | oracle CER 7.93% |
| E2-s8 | R5 subword 8k | — | — | — | |
| E2-s2 | R5 subword 2k | — | — | — | |
| E3 | R6 char + word | — | — | — | |
| E4 | M2 + best representation | — | — | — | |

## 6. Reproducing

```bash
uv run python scripts/build_features.py          # fits R2/R4/R5/R3 on train, reports on dev_select
uv run pytest tests/test_features.py -q          # round trips, alignment, one-hot, batching
```

| Artifact path | Contents |
|---|---|
| `artifacts/features/char/{src,tgt}/` | Character vocabularies (R1, R2) |
| `artifacts/features/word/{src,tgt}/` | Word vocabularies (R4, and the word ids of R6) |
| `artifacts/features/subword_{2k,8k}/{src,tgt}/spm.model` | Subword models (R5) |
| `artifacts/features/char_ngram/featurizer.joblib` | N-gram vectorizer (R3) |

Usage:

```python
from franco_to_arabic.features import load_representation
from franco_to_arabic.features.data import Seq2SeqDataset, TokenBudgetSampler, collate, load_pairs

src_encoder, tgt_tokenizer = load_representation("char_word")    # or "char", "word", "subword_8k"
sources, targets = load_pairs("data/processed/train_segments.parquet")
dataset = Seq2SeqDataset(sources, targets, src_encoder, tgt_tokenizer)   # encodes on the fly
sampler = TokenBudgetSampler([len(s) for s in sources], max_tokens=32_000)
# DataLoader(dataset, batch_sampler=sampler, collate_fn=collate, num_workers=8)
```
