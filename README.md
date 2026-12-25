# VN Product Search and Recommendation

Search a sample shop of 12,000 products by typing a sentence in Vietnamese or by giving a photo. Click a few products to get suggestions for what to look at next, including products that nobody has bought yet. The models run in the browser, so your sentence and your photo never leave your machine. The page itself is in Vietnamese.

**Live demo:** https://tranlynhathao.github.io/VN-Product-Search-Recommendation/

The page is a wall of all 12,000 products. A question moves every one of them: the best match goes to the middle, and the closer a product stands to it, the better it fits. A click on a product puts that one in the middle. A computer without a graphics card gets a plainer drawing of the same wall.

The sample sentences and sample photos on the page answer at once: their vectors were computed beforehand by the page itself. A sentence you type downloads the text models once (about 450 MB). Your own photo downloads the image model (about 190 MB).

<p align="center"><img src="docs/diagrams/architecture.svg" width="830" alt="Once, on the development machine, 12,000 product photos and names are encoded into an index with thumbnails. In the browser, a Vietnamese sentence with diacritics goes to the e5-small and SigLIP 2 text encoders; without diacritics a glossary turns it into English for BM25 and SigLIP 2. The scores are added with fixed weights. A photo goes to the SigLIP 2 image encoder and the nearest photos are returned. Clicked products give content-based suggestions. All three fill the shelf of results. The sample sentences and photos use stored vectors instead of the encoders."></p>

## Results

### Text search

100 Vietnamese sentences, each composed from a product photo without reading the product's name. 34 were used to choose the weights. The other 66 were scored once.

The top 10 of every method were pooled, shuffled, and shown without method or score to a vision model, which marked each product relevant or not by [a rule written beforehand](eval/judging_rule.md) (right kind of product and every attribute the sentence states). **The judge is a model looking at photos and names, not real shoppers.** It judged 6,725 pairs and found 422 relevant ([eval/judgments.json](eval/judgments.json)).

| Method (66 sentences) | Precision@5 | NDCG@10 |
| --- | --- | --- |
| Keywords (BM25) on the Vietnamese sentence | 0.015 (0.000 to 0.036) | 0.026 (0.001 to 0.064) |
| Keywords through a Vietnamese to English glossary | 0.133 (0.079 to 0.194) | 0.194 (0.122 to 0.273) |
| Text vectors (multilingual-e5-small) | 0.088 (0.046 to 0.139) | 0.144 (0.080 to 0.211) |
| Image vectors, multilingual CLIP | 0.082 (0.039 to 0.133) | 0.130 (0.066 to 0.196) |
| Image vectors, SigLIP 2 base | 0.385 (0.309 to 0.461) | 0.615 (0.528 to 0.704) |
| Best mix without SigLIP 2 | 0.200 (0.142 to 0.264) | 0.319 (0.236 to 0.401) |
| **In the page: SigLIP 2 0.7 + e5 0.3** | **0.364 (0.291 to 0.439)** | **0.630 (0.542 to 0.715)** |

Brackets are 95% intervals (bootstrap over sentences).

- SigLIP 2 is the change that matters. The mix in the page is 0.31 NDCG@10 above the best mix without it (0.21 to 0.41).
- Adding e5 to SigLIP 2 gains only 0.015 (-0.021 to 0.056). It is not clear that it helps at all.
- Precision@5 is low partly because a sentence has 4.3 relevant products on average (median 3). 8 of the 66 have none among those judged and score 0.

**Without diacritics.** Fed directly to the models, such a sentence reaches NDCG@10 0.046 (0.016 to 0.088). The page first turns it into English with the glossary (chosen on the 34). NDCG@10 rises to 0.234 (0.156 to 0.310), a gain of 0.188 (0.110 to 0.270). This is still far below typing with diacritics, and words missing from the glossary are lost.

**Finding the one target product** (the product whose photo the sentence was composed from; near-identical photos count): Recall@10 0.70 (0.60 to 0.80) and NDCG@10 0.49 (0.40 to 0.59). Without SigLIP 2: 0.34 and 0.20. This measure is strict, because many products look alike.

### Photo search

1,000 photos showing a product in the shop from another angle. SigLIP 2: Recall@1 0.445 (0.415 to 0.475), Recall@10 0.609 (0.581 to 0.638). Multilingual CLIP's image tower, CLIP ViT-B/32, measured the same way: 0.217 and 0.331.

The int8 image models give vectors that drift far from full precision (mean cosine 0.76 for SigLIP 2 on 200 photos, 0.89 for CLIP on 12,000, [eval/int8_vision.json](eval/int8_vision.json)). The index was therefore built at full precision and only the stored vectors are rounded to int8.

### Recommendations

Measured on video game purchases (Amazon Reviews 2023: 814,586 events, 94,762 shoppers, 25,612 products), **not on the sample shop**. Split by time: the first 80% to train, the next 10% to choose settings, the last 10% scored once (21,637 shoppers). NDCG@10:

| Method | All products | Ranking new products only |
| --- | --- | --- |
| Sequence model (SASRec) | 0.0106 (0.0098 to 0.0115) | cannot rank them |
| Two towers reading product names | 0.0094 (0.0086 to 0.0102) | 0.0223 (0.0204 to 0.0242) |
| Most popular | 0.0087 (0.0080 to 0.0094) | 0.0022 (0.0017 to 0.0027) |
| Matrix factorisation (ALS) | 0.0066 (0.0060 to 0.0074) | cannot rank them |
| Content similarity (in the page) | 0.0061 (0.0054 to 0.0067) | 0.0215 (0.0196 to 0.0234) |
| Item neighbours | 0.0046 (0.0040 to 0.0052) | cannot rank them |

- Over all products, SASRec beats "most popular" on NDCG, but their Recall@10 is the same (0.0174 and 0.0178). On the setting-choice part "most popular" was slightly ahead (0.0165 and 0.0158), so the order of these two is not certain.
- The clear difference is on **new products**: two towers and content similarity are about ten times better. Methods that only know product ids score at chance there.
- All scores are small: the right product is one of more than 25,000, the test window spans years, and no model is retrained inside it.
- The page uses content similarity because the sample shop has no purchase history.

Content similarity tends to fill the list with near-identical products, so the page reorders the first 50 (maximal marginal relevance, strength 0.5, chosen on the setting-choice part; [eval/kaggle/diversity.json](eval/kaggle/diversity.json)). NDCG@10 over all products stays at 0.0061. On new products it falls from 0.0215 to 0.0211. The products shown become a little less alike (mean similarity 0.904 to 0.896 on new products).

### In the browser

Apple M1 with 16 GB shared with other jobs, headless Chromium, WebAssembly on one thread, 10 typed sentences at each of two screen widths, measured twice ([eval/browser.json](eval/browser.json)):

| With the models loaded | First run | Second run |
| --- | --- | --- |
| One typed search, median | 1.71 and 1.74 s | 0.44 and 0.52 s |
| of which ranking 12,000 products | 0.08 and 0.13 s | 0.02 and 0.03 s |

The same page was measured both times. The spread most likely comes from other load on the machine. **The first goal of under 100 ms is not met** in either run.

Downloads: 453 MB for the first typed sentence, 186 MB more for your own photo ([eval/downloads.json](eval/downloads.json)). The first photo search with the model already cached took 8 s in the first run and 3 to 5 s in the second.

## Limits

- Product names are in English because the source data has no Vietnamese. The page adds a Vietnamese product type under each.
- Relevance was judged by a model. No real shopper and no second person has checked it. Only products that reached some method's top 10 were judged.
- The test sentences, the glossary and the product type labels were each composed in one pass and have not been checked by a second person. 66 sentences is a small set.
- The sample sentences on the page come from the 34 used to choose the weights. They show the page, they are not evidence of accuracy.
- The recommendation networks were trained once, with one seed.
- Not measured on WebGPU or on a real phone.

## Run it

The page needs no build step:

```bash
python3 -m http.server 8812 -d web        # then open http://127.0.0.1:8812/
pytest -q tests                           # needs node
node --test tests/wall.test.mjs           # places on the wall
node tests/samples.mjs                    # needs Playwright; downloads no model
node tests/samples.mjs --live             # also compares with the real models (about 640 MB)
```

Rebuild the data (about 3 GB of disk, in `work/` or the folder named by `DATA_DIR`):

```bash
pip install -r requirements.txt
cd scripts
python catalog.py && python sheets.py                        # catalogue and the 100 target products
python embed.py e5 siglip_vision && python export.py         # page data into web/data
python wall.py ../web                                         # all products in one picture, web/data/wall.webp
node precompute.mjs                                          # vectors of the samples (Playwright)
python recsys.py --data DATA_DIR --out ../eval/recsys.json   # recommendation study, CPU is enough
python embed.py clip_vision clip_vision_fp32 && python search_eval.py
python judge.py score && python judge.py report              # search scores from the stored judgments
```

## Sources and licences

The code is under [Apache-2.0](LICENSE). Data, photos and models keep their own licences.

- Product photos and descriptions: [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html), © Amazon.com, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Photos were resized and only part of the catalogue is used.
- Purchase history: [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023), used for measurement only and not redistributed here.
- Models: [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) (MIT) and [SigLIP 2 base](https://huggingface.co/google/siglip2-base-patch16-224) (Apache-2.0). For comparison only: [clip-ViT-B-32-multilingual-v1](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1) (Apache-2.0) and [CLIP ViT-B/32](https://github.com/openai/CLIP) (MIT). The page runs them with [Transformers.js](https://github.com/huggingface/transformers.js) (Apache-2.0).
