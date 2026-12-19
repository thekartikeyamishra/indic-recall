# Benchmark

Full numbers: [results/benchmark.md](../results/benchmark.md)

## Method

- **Data:** XQuAD-IN from Google's IndicGenBench. People translated the same questions and passages
  into 12 Indian languages. Each question has one correct passage out of 240.
- **Model:** multilingual-e5-small, 8-bit ONNX, on CPU. Not Param 2 Embedding.
- **Split:** fusion weights were chosen on Hindi and Telugu. Averages cover the other ten
  languages, or nine for romanised text (Urdu is excluded).
- **Ties** count against the method being measured.
- **Intervals** are 95% bootstrap intervals over whole questions, because every language has the
  same ones.

| Task | Gain in MRR@10 over the model alone |
|---|---|
| Same language | +0.073 (+0.061 to +0.086) |
| Romanised | +0.579 (+0.557 to +0.600) |
| Indian-language question, English text | +0.023 (+0.016 to +0.029) |
| English question, Indian-language text | -0.002 (-0.008 to +0.004), no clear difference |

`indicrecall bench` exits with an error if fusion is more than 0.01 worse than the model alone on
any task, so it can guard a release.

## What to be careful about

- A stronger model leaves less to gain. The same-language gain in particular may shrink.
- Romanised questions were generated with a transliteration library. People spell less regularly,
  so treat those scores as an upper bound. A test with real typed queries is the obvious next step.
- Keyword search alone beats fusion on romanised text, because this model is weak there and still
  has a vote. A higher weight helped romanised text but hurt English questions.
- Held-out results were visible during development. The spelling rules for Bengali and Assamese
  were added after seeing low scores there. The fusion weights were not chosen on held-out languages.
- 240 passages is a small collection. Absolute scores will be lower on a large one.

## Reference numbers

A generated test: 300 circulars that differ only in number, crop and department. 200 queries such as
"EX/AGRI/2026/017 ke baare mein batao". The model alone put the right circular first 13.5% of the
time, and Indic Recall 100%. That second figure is by design, since an exact match always wins.
