# Error Analysis Summary (test split, n=100 sampled errors) (fallback: official WP5 T1-only fallback outputs/; T2 target models pending)

- **Methods analyzed:** lexicon, pmi
- **Target T2 models pending `test.jsonl`:** phobert, visobert, llm-prompting, vit5, tfidf-logreg, cnn-kim
- **Primary priority hierarchy:** `rare_aspects > neutral_class > negation > abbreviations_teencode > implicit_sentiment`

| Error Category | Multi-label Tag Hits | Tag Share (%) | Primary Count | Primary Share (%) |
| --- | ---: | ---: | ---: | ---: |
| Rare Aspects (Khía cạnh hiếm) | 20 | 20.0% | 20 | 20.0% |
| Neutral Class (Lớp trung tính) | 55 | 55.0% | 44 | 44.0% |
| Negation (Phủ định) | 74 | 74.0% | 27 | 27.0% |
| Abbreviations / Teencode (Viết tắt) | 66 | 66.0% | 6 | 6.0% |
| Implicit Sentiment (Cảm xúc ngầm) | 42 | 42.0% | 3 | 3.0% |
