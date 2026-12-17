# Re-execution check: `analysis_contrastive_encoder.ipynb`

Re-executed from raw data in 65 s. Code cells: 30. **Identical: 30; differ: 0; errors: 0.**

Text outputs are compared exactly after normalising whitespace and memory addresses. Figures are compared by count only (column 3: committed → re-run); check them by eye.

| cell | status | figures | first line of code |
|---|---|---|---|
| 1 | identical | 0 → 0 | `import sys` |
| 2 | identical | 0 → 0 | `from pfspot import data` |
| 3 | identical | 0 → 0 | `print("Pitchfork:", data.PITCHFORK_DB.exists())` |
| 5 | identical | 0 → 0 | `pf = data.load_pitchfork()` |
| 6 | identical | 0 → 0 | `from pfspot import preprocess` |
| 7 | identical | 0 → 0 | `print("Album:")` |
| 8 | identical | 0 → 0 | `import pandas as pd` |
| 10 | identical | 0 → 0 | `# Make sure publication dates are stored as dates` |
| 12 | identical | 0 → 0 | `audio_features = data.AUDIO_FEATURES` |
| 14 | identical | 0 → 0 | `from pfspot import text` |
| 15 | identical | 0 → 0 | `cap_ratio = text.capitalization_ratio(` |
| 16 | identical | 0 → 0 | `import torch` |
| 17 | identical | 0 → 0 | `vocab = train_dtm.vocab` |
| 19 | identical | 0 → 0 | `def dtm_to_word_ids(dtm):` |
| 20 | identical | 0 → 0 | `X_train_tensor = torch.tensor(` |
| 22 | identical | 0 → 0 | `class ContrastiveEncoder(nn.Module):` |
| 23 | identical | 0 → 0 | `torch.manual_seed(42)` |
| 25 | identical | 0 → 0 | `def contrastive_loss(review_vectors, audio_vectors, temperature=0.07):` |
| 26 | identical | 0 → 0 | `optimizer = torch.optim.Adam(` |
| 29 | identical | 0 → 0 | `import re` |
| 30 | identical | 0 → 0 | `model.eval()` |
| 31 | identical | 0 → 0 | `ranked_albums = torch.argsort(` |
| 34 | identical | 0 → 0 | `with torch.no_grad():` |
| 35 | identical | 0 → 0 | `nearest_words("glacial")` |
| 36 | identical | 0 → 0 | `nearest_words("mechanical")` |
| 37 | identical | 0 → 0 | `nearest_words("dark")` |
| 38 | identical | 0 → 0 | `nearest_words("bright")` |
| 39 | identical | 0 → 0 | `nearest_words("noisy")` |
| 41 | identical | 0 → 0 | `from pathlib import Path` |
| 43 | identical | 0 → 0 | `` |

No differences.
