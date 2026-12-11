# Feature report (fitted on train, measured on dev_select)

Train segments: 5,867,638. Dev_select segments: 121,652.

| Representation | Side | Vocab | Unknown tokens | Chars/token | Length p50/p95/p99/max | Oracle CER | Exact round trip |
|---|---|---:|---:|---:|---|---:|---:|
| char | src | 446 | 0.0000% | 1.0 | 128/340/391/3821 | — | — |
| char | tgt | 493 | 0.0000% | 1.0 | 105/280/328/3524 | 0.0000% | 100.00% |
| word | src | 50,000 | 15.1045% | 4.983 | 25/68/85/919 | — | — |
| word | tgt | 50,000 | 6.1628% | 4.978 | 21/56/67/661 | 7.9346% | 35.94% |
| subword_2k | src | 2,000 | 0.0000% | 2.626 | 48/128/156/1619 | — | — |
| subword_2k | tgt | 2,000 | 0.0000% | 2.603 | 40/106/129/1296 | 0.0000% | 100.00% |
| subword_8k | src | 8,000 | 0.0000% | 3.315 | 38/102/127/1342 | — | — |
| subword_8k | tgt | 8,000 | 0.0000% | 3.554 | 29/78/96/945 | 0.0000% | 100.00% |

## Word coverage of dev tokens by the top-K train words

| Side | Types | Singletons | Dev OOV tokens | Top-K coverage |
|---|---:|---:|---:|---|
| src | 4,536,314 | 2,436,551 | 2.02% | 10k 74.5%, 30k 81.8%, 50k 84.9%, 100k 88.6%, 200k 91.6% |
| tgt | 1,127,057 | 500,535 | 0.51% | 10k 81.4%, 30k 90.8%, 50k 93.8%, 100k 96.6%, 200k 98.2% |

Char n-gram TF-IDF: 200,000 n-grams (n = [1, 4]) from 1,890,161 Franco word types; with 1 context word(s) each side the vector has 600,000 dimensions.
