# External benchmark data

Used only to choose how words are fed to the language model (`pfspot.language.benchmark_scores`).

| file | source | content |
|---|---|---|
| `SimLex-999.txt` | official release, https://fh295.github.io/SimLex-999.zip (Hill, Reichart & Korhonen, 2015) | 999 word pairs rated for *similarity* (0–10) |
| `wordsim353.tsv` | the copy shipped with gensim (`gensim/test/test_data/wordsim353.tsv`); the original site (cs.technion.ac.il/~gabr) was unreachable | 353 word pairs rated for *relatedness* (0–10) (Finkelstein et al., 2002) |
| `wordnet_adjectives.txt` | generated from WordNet 3.0 (NLTK `wordnet` corpus) by listing every word of the analysis vocabulary that has at least one adjective sense (`a` or `s`) | used to restrict acoustic-synonym candidates to descriptive words |
