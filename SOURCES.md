# Public training material and attribution

The shared continuation files are listed in `continuation/index.json`. Each numbered file `cNN.safetensors` has a matching `cNN.sources.json` containing the source identifiers for each pair, with English first, and the attribution for each identifier. The first two continuations use the same credited book collections and Hebrew articles as the first round. The next four use historical English and Hebrew books and encyclopedia articles in both languages. The transformation and license notes below apply to these continuation files as well.

The data in this repository are selected text windows for one bilingual research run. Each pair has 129 English token IDs followed by 129 Hebrew token IDs, in separate rows. The first token in a row supplies initial context. The 128 remaining positions are training targets. Each worker has 4,096 pairs.

## Finding the authors of any window

The companion file `shards/wN.sources.json` lists the source IDs in `sources_by_pair` in exactly the same order as the data, with English first. Look up each ID in `items`. It provides the original work or article URL, and the author, translator and edition when available. Links to article histories identify the Wikimedia contributors. This directory preserves citations to the original work, even after the text has been converted to IDs.

* **OpenStax, Rice University**. Access for free at [openstax.org](https://openstax.org/). Download for free from each book page listed in the source files. This material is adapted from the specific 2017–2023 editions whose license notices in the original front matter specify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The credited titles, copyright years, links to each free edition and pinned source digests appear under the English source IDs. The plain text snapshot is [crumb/openstax-text at 8f502ca](https://huggingface.co/datasets/crumb/openstax-text/tree/8f502ca45f9f05cb5673eae445b7a97a4e8c4349). Current web editions may have different terms.
* **Project Ben-Yehuda**. Hebrew public domain nonfiction provided by the project's volunteers. The original authors, translations, editions, permanent links and text digests are listed alongside each work. [Public domain snapshot](https://github.com/projectbenyehuda/public_domain_dump/tree/5e4277fead7b565f32cc4b352abd3565023a77d8). Historical works may be dated.
* **Hebrew Wikipedia contributors**. [2023-11-01 Hebrew training snapshot](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.he), first shard. Each article ID links to its page. Use the history tab for attribution. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
* **Hebrew Wikibooks and Wikivoyage contributors**. [Wikibooks](https://dumps.wikimedia.org/hewikibooks/20261201/) and [Wikivoyage](https://dumps.wikimedia.org/hewikivoyage/20261201/) snapshots. The source map links to each specific revision. Use the history tab for attribution. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

* **English Wikipedia contributors**. [2023-11-01 English training snapshot](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en). The per-worker credit files link to articles and their histories. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
* **Historical English books**. Public domain editions in the United States obtained through [Project Gutenberg](https://www.gutenberg.org/). See the credit files for authors, translators and individual book links. The excerpts omit the distribution headers, footers and notices. Check local rights before redistributing outside the United States. Historical descriptions may be outdated.

## Development data

[wiki-dev-4096.json](wiki-dev-4096.json) contains public development passages adapted from the Hebrew and English Wikipedia snapshots cited above. Each record credits the contributors through an article link. Open its history to identify the contributors and revisions. The text was cleaned, filtered, encoded with the project tokenizer and cropped to the last 49 tokens per passage. Only the last 32 tokens of each window are scored. These adaptations are provided under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Keep them out of training. This file contains no final test material.

## Changes

The excerpts were screened for training and evaluation separation, then filtered for language, code, contact information and markup. Formatting, repeated passages, some references and exercises were removed. Punctuation and spacing may have been normalized. Some adjacent passages in one work were joined. Each excerpt was cut to length and encoded with the project tokenizer. Adaptations of Wikimedia text remain available under CC BY-SA 4.0. The fifteen data files are distributed under CC BY-SA 4.0, preserving earlier rights and attribution for the individual works. No affiliation or endorsement is implied. Automatic filtering cannot guarantee that every sentence is current or correct.

## Shared parent

The parent is a research model trained from random initialization on public Hebrew and English encyclopedia text, through 880,640 training target tokens at step 866. Its tokenizer was trained separately in the project on public data before the request for language-only training. It can represent technical symbols. Model training here receives only the fixed token arrays, never the source files for the trainer or personal conversation logs. Neither pretrained model weights nor teacher responses are part of this release. The layout uses a common decoder format for compatibility.
