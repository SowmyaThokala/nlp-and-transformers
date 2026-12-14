# IMDB Sentiment Classification — NLP, LSTM and Transformers

Academic deep learning project exploring text representations and sequence architectures for binary movie-review sentiment classification.

## Objective
Compare dataset sizes, trainable word embeddings, 1D convolution, bidirectional LSTM, padding masks, self-attention and pretrained GloVe representations.

## Dataset and methodology
- Keras IMDB: 50,000 labeled reviews in the original training/test partitions.
- Vocabulary: 10,000 token IDs; padded/truncated sequence length: 150.
- Experiments use different training subsets, commonly 10,000 validation and 5,000 nominal test samples.
- Raw Stanford IMDB reviews and GloVe 6B 100-dimensional vectors are used in Model 9.
- ModelCheckpoint monitors validation loss; sigmoid outputs and binary cross-entropy are used for classification.
- Models 6, 10 and 11 are demonstrations with synthetic or placeholder data, not comparable IMDB benchmarks.

## Architecture
`Token IDs → Embedding or one-hot encoding → Dense / Conv1D / BiLSTM / Transformer encoder → Sigmoid`

The custom Transformer encoder uses two attention heads, residual connections, layer normalization and a feed-forward projection. The classifier uses 150-dimensional embeddings, global max pooling and dropout. It does not include positional embeddings or enable padding masking, and is not an LLM or generative model.

## Recorded experimental results

| Model | Architecture | Actual training samples | Recorded evaluation accuracy | Loss |
|---|---|---:|---:|---:|
| 1 | Embedding + Flatten + Dense | 100 | 50.80% | 0.6928 |
| 2 | Embedding + Flatten + Dense | 5,000 | 86.60% | 0.3169 |
| 3 | Embedding + Flatten + Dense | 10,000 | 87.62% | 0.2823 |
| 4 | Embedding + Conv1D | 10,000 | 84.38% | 0.3886 |
| 5 | One-hot + BiLSTM | 10,000 | 88.32% | 0.2951 |
| 6 | Embedding + BiLSTM (synthetic random data) | 24,000 | 49.30% | 0.696 |
| 6.1 | Embedding + BiLSTM | 20,000 | 90.42% | 0.3546 |
| 7 | Masked embedding + BiLSTM | 20,000 | 86.92% | 0.3046 |
| 8 | Custom Transformer encoder | 20,000 | 88.50% | 0.2760 |
| 9 | Frozen GloVe + LSTM | 100 | 68.24% | 0.6524 |
| 10 | Four stacked LSTMs, random frozen embeddings | 3 | Not evaluated | — |
| 11 | Two stacked LSTMs, reused embedding matrix | 3 | Not evaluated | — |

These are historical saved notebook outputs, **not independently verified test benchmarks**. In particular, 90.42% and 88.50% must not be presented as clean held-out results.

## Evaluation limitations
- Models 1–5 and 6.1–8 mix the original IMDB train and test partitions before sampling development data, then sample test reviews from the original test partition. This permits overlap and compromises independent evaluation.
- Model 6 generates random token IDs and random labels. Its near-chance accuracy is not a sentiment benchmark.
- Model 9 fits the tokenizer before the training/validation split and takes the first 5,000 test reviews after reading negative reviews first; its test subset is entirely negative.
- Models 10–11 use three placeholder texts and empty validation partitions, despite headings describing larger datasets. Model 10 initializes random embeddings, which Model 11 reuses; neither establishes pretrained GloVe performance.
- Model 2's plotting cell can reuse a stale training-accuracy variable.
- Original notebook conclusions should be interpreted in light of these limitations.

## Technology stack
Python, TensorFlow, Keras, NumPy, Pandas, scikit-learn, Matplotlib, Seaborn, NLP, word embeddings, GloVe, Conv1D, BiLSTM, multi-head self-attention, Google Colab.

## How to run
1. Open `IMDB_Text_Sequence_Classification.ipynb` in Google Colab (GPU recommended).
2. Use a compatible TensorFlow/Keras 2.12 environment (Python 3.10 is a suggested starting point). The notebook starts with a TensorFlow 2.12 installation cell; install dependencies using `pip install -r requirements.txt` in a compatible environment.
3. Run the relevant sections in order. Restart the runtime after changing TensorFlow versions if needed.
4. Keras IMDB downloads automatically; the raw IMDB and GloVe sections use shell download commands and Colab paths. GloVe download is approximately 822 MiB compressed.
5. Models 10–11 require replacing placeholder data and rebuilding the embedding matrix before meaningful training. The one-hot model can consume substantial memory.

The original notebook uses mixed historical runtime outputs; exact environment reproduction and end-to-end execution have not been verified. Local Jupyter execution requires adapting Colab-specific imports and paths.

## Future improvements
- Preserve the original test partition and create disjoint, stratified validation subsets from training data only.
- Fit tokenizers only on training data; evaluate on a balanced test set.
- Replace placeholder and random datasets with real labeled reviews.
- Add positional encoding and padding-aware attention to the Transformer.
- Repeat training with fixed seeds and report precision, recall, F1 and confusion matrices.
- Use a consistent, versioned runtime and model checkpoints.

## Author
Sowmya Thokala — Academic Deep Learning Project
