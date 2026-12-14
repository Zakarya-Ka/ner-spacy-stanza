---
title: NER-analysis-based-on-spaCy Stanza
emoji: 👀
colorFrom: gray
colorTo: green
sdk: gradio
sdk_version: 6.19.0
python_version: '3.13'
app_file: app.py
pinned: false
license: mit
---
# NER Analysis with spaCy & Stanza

[![Open in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-md.svg)](https://huggingface.co/spaces/Zakarya-Ka/NER-analysis-based-on-spaCy_Stanza)

Upload one or more `.txt` files and extract **people, locations, organizations, products, creative works and groups** with spaCy, Stanza, or both side by side. The app also shows how the entities are distributed across the six categories.

🚀 **Live demo:** https://huggingface.co/spaces/Zakarya-Ka/NER-analysis-based-on-spaCy_Stanza

<!-- SCREENSHOT: after you add images/screenshot.png, remove the comment markers around the next line -->
![App screenshot](images/screenshot.png) 

## How to use the app

1. Open the [live demo](https://huggingface.co/spaces/Zakarya-Ka/NER-analysis-based-on-spaCy_Stanza).
2. Upload one or more `.txt` files. You can try [`examples/sample_ner_text.txt`](examples/sample_ner_text.txt), a short text written like tweets and forum posts that contains all six entity types.
3. Choose spaCy, Stanza, or both.
4. Run the analysis and look at the extracted entities and their distribution.

## Run it locally

```bash
git clone https://github.com/Zakarya-Ka/ner-spacy-stanza.git
cd ner-spacy-stanza
pip install -r requirements.txt
python app.py
```

The app uses spaCy's `en_core_web_sm` model, which you can install with:

```bash
python -m spacy download en_core_web_sm
```

If the Stanza English models are not downloaded automatically when the app starts, run `python -c "import stanza; stanza.download('en')"` once.

## Why spaCy and Stanza? (Methodology & Results)

This app is based on a term paper in which I compared three off-the-shelf English NER libraries (spaCy, Stanza and Flair) on noisy, user-generated text. spaCy and Stanza were chosen for the app because of the results below. The full paper is available on request (see the end of this section).

### Methodology

- **Data:** the test split of the [WNUT 2017](https://huggingface.co/datasets/wnut_17) benchmark (1,287 posts from Twitter, Reddit and StackExchange, 1,079 gold entities). It contains noisy text (misspellings, slang, new and unusual names) with gold-standard annotations for six entity types: person, location, corporation, product, creative-work and group.
- **No fine-tuning:** every model was used exactly as distributed, to measure what a practitioner gets "out of the box".
- **Fair comparison:**
  - All libraries received the same pre-tokenized WNUT tokens, so no library could shift word boundaries.
  - Each library's own labels were mapped to the six WNUT labels (e.g. GPE/LOC → location, ORG → corporation, NORP → group, WORK_OF_ART → creative-work, PRODUCT → product).
  - Overlapping predictions were reduced to the longest non-overlapping span.
- **Metrics:** precision, recall and F1 with exact span and type matching (the shared task's main metric), plus the total runtime on the test set.
- **Models used in the study:** spaCy `en_core_web_trf` (transformer pipeline), Stanza with `tokenize_pretokenized=True`, Flair `flair/ner-english-large`.
- **Note:** the app in this repository uses spaCy's smaller `en_core_web_sm` pipeline, not the transformer pipeline from the study (see Limitations).

### Results

Scores per entity type (P = precision, R = recall, F1), exact span and type match:

| Label | Gold entities | spaCy P / R / F1 | Stanza P / R / F1 | Flair P / R / F1 |
|---|---:|---|---|---|
| person | 429 | 0.62 / 0.72 / 0.66 | 0.69 / 0.49 / 0.57 | 0.65 / 0.76 / **0.70** |
| location | 150 | 0.73 / 0.44 / 0.55 | 0.66 / 0.44 / 0.53 | 0.74 / 0.57 / **0.65** |
| corporation | 66 | 0.17 / 0.61 / **0.27** | 0.16 / 0.39 / 0.23 | 0.14 / 0.71 / 0.23 |
| product | 127 | 0.39 / 0.14 / **0.21** | 0.52 / 0.09 / 0.15 | 0.00 / 0.00 / 0.00 |
| creative-work | 142 | 0.47 / 0.32 / **0.38** | 0.30 / 0.16 / 0.21 | 0.00 / 0.00 / 0.00 |
| group | 165 | 0.45 / 0.12 / **0.19** | 0.44 / 0.10 / 0.16 | 0.00 / 0.00 / 0.00 |
| **Overall (micro avg)** | 1,079 | 0.49 / 0.46 / **0.48** | 0.50 / 0.33 / 0.40 | 0.48 / 0.42 / 0.45 |
| **Runtime (test set)** | | 2 min 11 s | **1 min 04 s** | 26 min 29 s |

What the numbers show:

- **spaCy** had the best overall F1 (0.48) and the best F1 on four of the six types, including the hard long-tail types creative-work and product. It detected all six types and ran in just over two minutes, even with a transformer model.
- **Stanza** was the fastest by a wide margin and, like spaCy, detected all six types. It is the most cautious of the three: its overall precision is the highest (0.50), but its recall is the lowest (0.33), so it misses more entities.
- **Flair** was the best on person and location (F1 0.70 and 0.65), but it found none of the product, creative-work and group entities (F1 0.00) and was about 12 times slower than spaCy. Its overall F1 (0.45) is still above Stanza's because person and location make up more than half of the gold entities (579 of 1,079).

### Why these two libraries?

- **spaCy** gave the best balance of coverage and accuracy at a reasonable speed, which makes it the best general-purpose choice.
- **Stanza** is the fast and consistent alternative: it covers every entity type, with no label failing completely, and it needs about one twenty-fifth of Flair's runtime.
- **Flair** was left out of the app: it only works for three of the six entity types and is far slower, which makes it a poor fit for an interactive tool that should handle all six types.
- The app lets you run spaCy, Stanza, or both side by side on your own text files.

### Limitations

- English only, and a single benchmark (WNUT 2017 test split).
- Results depend on my label mapping and overlap handling, and on the hardware used for the runtimes.
- No fine-tuning, no confidence intervals and no detailed error analysis.
- The study evaluated spaCy's transformer pipeline `en_core_web_trf`, while this app uses the smaller `en_core_web_sm` pipeline. The small model is faster and lighter but generally less accurate, so the app's spaCy results can differ from (and are likely lower than) the spaCy numbers above. The Stanza setup in the app may also differ from the study.

### Data and references

- Derczynski, L., Nichols, E., van Erp, M., and Limsopatham, N. (2017). *Results of the WNUT2017 Shared Task on Novel and Emerging Entity Recognition.* Proceedings of the 3rd Workshop on Noisy User-generated Text, pp. 140–147. [ACL Anthology](https://aclanthology.org/W17-4418/), DOI: [10.18653/v1/W17-4418](https://doi.org/10.18653/v1/W17-4418)
- WNUT 2017 dataset on the [Hugging Face Hub](https://huggingface.co/datasets/wnut_17) (original data: [leondz/emerging_entities_17](https://github.com/leondz/emerging_entities_17), task page: [noisy-text.github.io/2017](http://noisy-text.github.io/2017/emerging-rare-entities.html)). Licence listed on the dataset card: CC BY 4.0.

### Full paper

The full term paper is available on request. Please [open an Issue](https://github.com/Zakarya-Ka/ner-spacy-stanza/issues/new) in this repository and I will get back to you.

## License

This project is released under the MIT License (see the `LICENSE` file).
