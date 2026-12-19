# Benchmark results

Embedding model: `multilingual-e5-small-onnx|model_quantized.onnx`  
Data: XQuAD-IN test, 400 questions per language, 240 passages per language.  
Summary languages: bn, gu, kn, ml, mr, pa, ta, as, or, ur

MRR@10 (share of questions with the right passage first in brackets). Higher is better.

| Task | dense | keyword | rrf | indicrecall | gain over dense, 95% interval |
|---|---|---|---|---|---|
| same | 0.898 (85%) | 0.947 (92%) | 0.949 (92%) | 0.971 (95%) | +0.073 (+0.061 to +0.086) |
| romanised | 0.166 (10%) | 0.833 (78%) | 0.479 (36%) | 0.745 (70%) | +0.579 (+0.557 to +0.600) |
| to-en | 0.766 (67%) | 0.247 (21%) | 0.549 (45%) | 0.789 (70%) | +0.023 (+0.016 to +0.029) |
| from-en | 0.841 (76%) | 0.208 (14%) | 0.423 (37%) | 0.839 (76%) | -0.002 (-0.008 to +0.004) |

## By language (MRR@10)

| Task | Language | dense | keyword | rrf | indicrecall |
|---|---|---|---|---|---|
| same | hi (tuned) | 0.935 | 0.975 | 0.965 | 0.984 |
| same | te (tuned) | 0.912 | 0.930 | 0.950 | 0.969 |
| same | bn | 0.911 | 0.946 | 0.949 | 0.976 |
| same | gu | 0.893 | 0.941 | 0.943 | 0.968 |
| same | kn | 0.913 | 0.953 | 0.951 | 0.971 |
| same | ml | 0.920 | 0.939 | 0.959 | 0.975 |
| same | mr | 0.902 | 0.937 | 0.951 | 0.968 |
| same | pa | 0.885 | 0.968 | 0.955 | 0.975 |
| same | ta | 0.923 | 0.956 | 0.955 | 0.973 |
| same | as | 0.835 | 0.943 | 0.938 | 0.967 |
| same | or | 0.892 | 0.938 | 0.947 | 0.968 |
| same | ur | 0.899 | 0.952 | 0.940 | 0.966 |
| romanised | hi (tuned) | 0.278 | 0.946 | 0.615 | 0.909 |
| romanised | te (tuned) | 0.256 | 0.864 | 0.593 | 0.806 |
| romanised | bn | 0.200 | 0.909 | 0.525 | 0.841 |
| romanised | gu | 0.199 | 0.863 | 0.484 | 0.845 |
| romanised | kn | 0.211 | 0.879 | 0.562 | 0.804 |
| romanised | ml | 0.141 | 0.628 | 0.460 | 0.433 |
| romanised | mr | 0.159 | 0.810 | 0.492 | 0.718 |
| romanised | pa | 0.153 | 0.933 | 0.481 | 0.912 |
| romanised | ta | 0.114 | 0.807 | 0.403 | 0.671 |
| romanised | as | 0.140 | 0.770 | 0.407 | 0.659 |
| romanised | or | 0.177 | 0.899 | 0.500 | 0.825 |
| to-en | hi (tuned) | 0.881 | 0.299 | 0.476 | 0.892 |
| to-en | te (tuned) | 0.796 | 0.305 | 0.631 | 0.831 |
| to-en | bn | 0.818 | 0.277 | 0.529 | 0.833 |
| to-en | gu | 0.719 | 0.234 | 0.465 | 0.749 |
| to-en | kn | 0.798 | 0.289 | 0.649 | 0.829 |
| to-en | ml | 0.800 | 0.257 | 0.587 | 0.818 |
| to-en | mr | 0.801 | 0.236 | 0.533 | 0.821 |
| to-en | pa | 0.723 | 0.285 | 0.453 | 0.766 |
| to-en | ta | 0.774 | 0.148 | 0.525 | 0.784 |
| to-en | as | 0.661 | 0.173 | 0.406 | 0.674 |
| to-en | or | 0.746 | 0.233 | 0.527 | 0.773 |
| to-en | ur | 0.825 | 0.343 | 0.819 | 0.843 |
| from-en | hi (tuned) | 0.874 | 0.267 | 0.512 | 0.887 |
| from-en | te (tuned) | 0.871 | 0.272 | 0.466 | 0.868 |
| from-en | bn | 0.849 | 0.247 | 0.468 | 0.858 |
| from-en | gu | 0.828 | 0.210 | 0.421 | 0.825 |
| from-en | kn | 0.854 | 0.267 | 0.482 | 0.868 |
| from-en | ml | 0.869 | 0.209 | 0.445 | 0.874 |
| from-en | mr | 0.843 | 0.194 | 0.433 | 0.843 |
| from-en | pa | 0.829 | 0.206 | 0.450 | 0.829 |
| from-en | ta | 0.825 | 0.112 | 0.274 | 0.824 |
| from-en | as | 0.798 | 0.133 | 0.355 | 0.780 |
| from-en | or | 0.831 | 0.233 | 0.455 | 0.833 |
| from-en | ur | 0.881 | 0.271 | 0.451 | 0.858 |
