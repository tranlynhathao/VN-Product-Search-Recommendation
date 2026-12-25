# VN Product Search and Recommendation

Describe a thing or give a photo and a sample shop of 11,917 products rearranges around the best match. If the shop does not sell it, a sign says so instead of showing the nearest wrong thing. Click a few products to get suggestions for what to look at next, including products that nobody has bought yet. The models run in the browser, so your words and your photo never leave your machine.

**Live demo:** https://tranlynhathao.github.io/VN-Product-Search-Recommendation/

The page is a wall of all the products. A question moves every one of them: the best match goes to the middle, products that fit keep their colour, and the others fade. A click on a product puts that one in the middle. A computer without a graphics card gets a plainer drawing of the same wall.

The sample sentences and sample photos on the page answer at once: their vectors were computed beforehand by the page itself. A sentence you type downloads the text models once (about 450 MB). Your own photo downloads the image model (about 190 MB).

<p align="center"><img src="docs/diagrams/architecture.svg" width="830" alt="Once, on the development machine, 11,917 product photos and names are encoded into an index with thumbnails. In the browser, a sentence goes to the SigLIP 2 and e5-small text encoders. Products are ranked by the picture score plus half of the name score. If the sentence describes no product better than 5,595 other product names do, the page shows a sign saying not in this shop; otherwise what fits is shown in colour and the rest pale. A photo goes to the SigLIP 2 image encoder and the nearest photos are shown. Clicked products give suggestions with similar content. The samples use stored vectors instead of the encoders."></p>

## Results

### Does it have what I ask for?

The first version of this page always showed the nearest products. Asked for jeans, which the shop does not sell, it answered with a belt, shoes and fabric. Its test had only long descriptions of products that were there, so it never saw the fault.

The page now compares the question with 5,595 other product names. For every product it knows how well the best of those names describes its picture. A product fits only if the question describes its picture better, with help from the product's own name. The shop has the thing when at least one product fits.

68 things the shop sells and 53 it does not sell, asked in one to four words ([eval/short_queries.tsv](eval/short_queries.tsv)). They were labelled by searching all product names before any model saw them, and scored once:

| | English | Vietnamese |
| --- | --- | --- |
| The first result is the right kind of thing | 93% (84 to 97) | 47% (36 to 59) |
| Right kind among the first ten | 90% (84 to 94) | 43% (35 to 51) |
| Says it has it, when it has | 90% (80 to 95) | 76% (65 to 85) |
| Says it has not, when it has not | 96% (87 to 99) | 83% (71 to 91) |
| A long description finds the very product, in the first ten | 89% (80 to 95) | 76% (64 to 84) |

Brackets are 95% intervals. “Right kind” means that the product's name matches a word pattern written for the question; when the shop has fewer than ten such products, only as many places are counted.

- In English it missed “pacifier”, “mop”, “safe”, “hand truck”, “tie clip”, “swimming cap”, “easel” and wrongly claimed to have “cowboy hat”, “tweezers”.
- Of the products kept in colour, 85% (80 to 90) are the right kind.
- **Vietnamese is clearly worse.** The page marks those answers as guesses and suggests asking in English.
- All 369 English questions were also typed into the page itself ([tests/live.mjs](tests/live.mjs)). 3 verdicts differed from this study, which leaves 60 of the 68 things found and 51 of the 53 refused.
- The rule was chosen on 248 other questions. On those it reaches 95% and 99% for the two verdicts in English. An earlier rule averaged the three best matches and missed things the shop has only one of, such as a violin or a sewing machine.
- The questions were made up for this test. No shopper was asked, and no second person has checked the labels.

### Which model

This comparison was made on the 100 long sentences in Vietnamese, before the page moved to English.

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
| **SigLIP 2 0.7 + e5 0.3** (first version of the page) | **0.364 (0.291 to 0.439)** | **0.630 (0.542 to 0.715)** |

Brackets are 95% intervals (bootstrap over sentences).

- SigLIP 2 is the change that matters. The last mix is 0.31 NDCG@10 above the best mix without it (0.21 to 0.41).
- Adding e5 to SigLIP 2 gains only 0.015 (-0.021 to 0.056). It is not clear that it helps at all.
- Precision@5 is low partly because a sentence has 4.3 relevant products on average (median 3). 8 of the 66 have none among those judged and score 0.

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

Apple M1 with 16 GB shared with other jobs, headless Chromium, WebAssembly on one thread, 10 typed sentences at each of two screen widths, measured twice ([eval/browser.json](eval/browser.json)). These times are from the first version of the page; the text models are the same:

| With the models loaded | First run | Second run |
| --- | --- | --- |
| One typed search, median | 1.71 and 1.74 s | 0.44 and 0.52 s |
| of which ranking 12,000 products | 0.08 and 0.13 s | 0.02 and 0.03 s |

The same page was measured both times. The spread most likely comes from other load on the machine. **The first goal of under 100 ms is not met** in either run.

Downloads: 453 MB for the first typed sentence, 186 MB more for your own photo ([eval/downloads.json](eval/downloads.json)). The first photo search with the model already cached took 8 s in the first run and 3 to 5 s in the second.

## Limits

- The page is built for English. In Vietnamese the text models are much weaker, and the page says so.
- About one thing in ten that the shop sells is reported as missing, and a few absent things are claimed. A photo always gets an answer, even when the shop has nothing like it.
- 83 of the 12,000 entries are fabric samples or pictures without a product, and are left out of the wall.
- Relevance in the model comparison was judged by a model. Only products that reached some method's top 10 were judged.
- The long test sentences and the glossary were each composed in one pass and have not been checked by a second person. 66 sentences is a small set.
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
node tests/live.mjs                       # types all 369 questions and compares the verdicts with the study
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
python judge.py score && python judge.py report              # model comparison from the stored judgments
python short_search.py                                       # does it have what I ask for? Needs the product taxonomy below
```

## Sources and licences

The code is under [Apache-2.0](LICENSE). Data, photos and models keep their own licences.

- Product photos and descriptions: [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html), © Amazon.com, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Photos were resized and only part of the catalogue is used.
- Purchase history: [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023), used for measurement only and not redistributed here.
- Product names to compare with: the leaves of [Google's product taxonomy](https://www.google.com/basepages/producttype/taxonomy.en-US.txt), saved as `judge/google_product_taxonomy.txt` in the data folder. The list is not redistributed; the page holds one number per product computed from it.
- Models: [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) (MIT) and [SigLIP 2 base](https://huggingface.co/google/siglip2-base-patch16-224) (Apache-2.0). For comparison only: [clip-ViT-B-32-multilingual-v1](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1) (Apache-2.0) and [CLIP ViT-B/32](https://github.com/openai/CLIP) (MIT). The page runs them with [Transformers.js](https://github.com/huggingface/transformers.js) (Apache-2.0).
