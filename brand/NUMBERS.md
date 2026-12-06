# Numbers on the cards

Every number in `cards.html` comes from a file in this repo. Change a card only when its source changes.

| on the card | value in the source | source | what it measures |
|---|---|---|---|
| **64 ms** to read one photo | `ms_per_image_70_median = 63.958292` | `docs/results/s6_iPhone14,3.json` (s6_device) | median time to embed one photo at image budget 70, over 1,000 photos from the photo library, iPhone 13 Pro Max (`iPhone14,3`), PhotoSearchDemo's benchmark. Also in `docs/release-notes/v1.0.0.md` |
| **1,000** real photos | `budgets.70.ms_per_image.count = 1000` | same file | how many photos that median covers |
| **iPhone 13 Pro Max** | `device_model = iPhone14,3` | same file | the only device benchmarked so far |
| **6.7 ms** to answer a search | `ms_per_query_median = 6.683708` | same file | median time to embed one text query, over 20 queries, same phone |
| **353 MB**, one download | `max_download_mb = 352.911` | `docs/RESULTS.md` (s4_compress gate) | the larger of the two per-budget device downloads (`EmbeddingGemma2-b280.aar`, 352.911 MB). The budget-70 download, which the iPhone 13 Pro Max gets, is 343.178 MB. Both are LZFSE Apple Archives of the model package plus the tokenizer |
| **96%** of the top 10 results match the full-size model | `min_recall_at_10 = 0.961667` | `docs/RESULTS.md` (s4_compress gate) | recall@10 of the shipped compressed model (`int8_table4`) against the FP model on the same bucketed images, worst of the two image budgets, using the 120 text queries. "Full-size model" = the uncompressed FP model; "shrank it" = the int8/int4 weight compression |
| **200** texts, **200** images | fixture counts | `README.md` (s0_reference row), `fixtures/` | the test set every stage is checked on |

Words without a number: "It all runs on the phone" and "search runs right on the phone" come from README.md ("searches them by text,
fully on-device") and the Swift package, which downloads the model once and then embeds on the device. "Free on Hugging
Face": the model is published at `delavalom/embeddinggemma-2-coreml`; the code is Apache-2.0 (see `LICENSE`).
