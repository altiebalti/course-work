# Datasets & Pretrained Models

This document lists all external datasets and pretrained models used in the project,
along with their citations and licenses.

---

## Datasets

### 1. dair-ai/emotion (CARER)

| | |
|---|---|
| **Description** | English Twitter messages labeled with 6 basic emotions: anger, fear, joy, love, sadness, surprise. We use the `split` configuration (16K train / 2K val / 2K test). In our 4-class scheme love is merged into joy, surprise is dropped. |
| **Authors** | Elvis Saravia, Hsien-Chi Toby Liu, Yen-Hao Huang, Junlin Wu, Yi-Shin Chen |
| **Year** | 2018 |
| **Paper** | CARER: Contextualized Affect Representations for Emotion Recognition |
| **Venue** | EMNLP 2018 |
| **DOI** | [10.18653/v1/D18-1404](https://doi.org/10.18653/v1/D18-1404) |
| **HuggingFace** | <https://huggingface.co/datasets/dair-ai/emotion> |
| **License** | Educational and research purposes only |

```bibtex
@inproceedings{saravia-etal-2018-carer,
    title     = "{CARER}: Contextualized Affect Representations for Emotion Recognition",
    author    = "Saravia, Elvis and Liu, Hsien-Chi Toby and Huang, Yen-Hao
                 and Wu, Junlin and Chen, Yi-Shin",
    booktitle = "Proceedings of the 2018 Conference on Empirical Methods
                 in Natural Language Processing",
    month     = oct # "-" # nov,
    year      = "2018",
    address   = "Brussels, Belgium",
    publisher = "Association for Computational Linguistics",
    url       = "https://aclanthology.org/D18-1404/",
    doi       = "10.18653/v1/D18-1404",
    pages     = "3687--3697",
}
```

### 2. GoEmotions (simplified)

| | |
|---|---|
| **Description** | ~58K English Reddit comments annotated with 27 emotion categories + neutral (28 total). We use the `simplified` config and map 28 labels down to our 4 classes; neutral, surprise-group, and confusion/curiosity/realization are discarded. |
| **Authors** | Dorottya Demszky, Dana Movshovitz-Attias, Jeongwoo Ko, Alan Cowen, Gaurav Nemade, Sujith Ravi |
| **Year** | 2020 |
| **Paper** | GoEmotions: A Dataset of Fine-Grained Emotions |
| **Venue** | ACL 2020 |
| **DOI** | [10.18653/v1/2020.acl-main.372](https://doi.org/10.18653/v1/2020.acl-main.372) |
| **HuggingFace** | <https://huggingface.co/datasets/google-research-datasets/go_emotions> |
| **License** | Apache-2.0 |

```bibtex
@inproceedings{demszky-etal-2020-goemotions,
    title     = "{G}o{E}motions: A Dataset of Fine-Grained Emotions",
    author    = "Demszky, Dorottya and Movshovitz-Attias, Dana and Ko, Jeongwoo
                 and Cowen, Alan and Nemade, Gaurav and Ravi, Sujith",
    booktitle = "Proceedings of the 58th Annual Meeting of the Association
                 for Computational Linguistics",
    month     = jul,
    year      = "2020",
    address   = "Online",
    publisher = "Association for Computational Linguistics",
    url       = "https://aclanthology.org/2020.acl-main.372/",
    doi       = "10.18653/v1/2020.acl-main.372",
    pages     = "4040--4054",
}
```

---

## Pretrained Models

### 3. XLM-RoBERTa Base

| | |
|---|---|
| **Description** | Multilingual transformer (~278M params) pre-trained on 2.5 TB of CommonCrawl data in 100 languages using masked language modeling. Used as the base model for fine-tuning in notebooks 04 and 05. |
| **Authors** | Alexis Conneau, Kartikay Khandelwal, Naman Goyal, Vishrav Chaudhary, Guillaume Wenzek, Francisco Guzman, Edouard Grave, Myle Ott, Luke Zettlemoyer, Veselin Stoyanov |
| **Year** | 2020 |
| **Paper** | Unsupervised Cross-lingual Representation Learning at Scale |
| **Venue** | ACL 2020 |
| **DOI** | [10.18653/v1/2020.acl-main.747](https://doi.org/10.18653/v1/2020.acl-main.747) |
| **HuggingFace** | <https://huggingface.co/FacebookAI/xlm-roberta-base> |
| **License** | MIT |

```bibtex
@inproceedings{conneau-etal-2020-unsupervised,
    title     = "Unsupervised Cross-lingual Representation Learning at Scale",
    author    = "Conneau, Alexis and Khandelwal, Kartikay and Goyal, Naman
                 and Chaudhary, Vishrav and Wenzek, Guillaume
                 and Guzm{\'a}n, Francisco and Grave, Edouard and Ott, Myle
                 and Zettlemoyer, Luke and Stoyanov, Veselin",
    booktitle = "Proceedings of the 58th Annual Meeting of the Association
                 for Computational Linguistics",
    month     = jul,
    year      = "2020",
    address   = "Online",
    publisher = "Association for Computational Linguistics",
    url       = "https://aclanthology.org/2020.acl-main.747/",
    doi       = "10.18653/v1/2020.acl-main.747",
    pages     = "8440--8451",
}
```

### 4. Emotion English DistilRoBERTa-base (Hartmann)

| | |
|---|---|
| **Description** | Fine-tuned DistilRoBERTa-base for emotion classification. Predicts 7 labels: anger, disgust, fear, joy, neutral, sadness, surprise. Trained on a balanced mix of 6 emotion datasets (~20K samples). Used for zero-shot evaluation in notebook 03. |
| **Author** | Jochen Hartmann (Technical University of Munich) |
| **Year** | 2022 (model); 2023 (paper) |
| **Paper** | More than a Feeling: Accuracy and Application of Sentiment Analysis |
| **Journal** | International Journal of Research in Marketing, 40(1), 75-87 |
| **DOI** | [10.1016/j.ijresmar.2022.05.005](https://doi.org/10.1016/j.ijresmar.2022.05.005) |
| **HuggingFace** | <https://huggingface.co/j-hartmann/emotion-english-distilroberta-base> |
| **License** | Not explicitly specified (base model: Apache-2.0) |

```bibtex
@article{hartmann2023morethanfeeling,
    title   = {More than a Feeling: Accuracy and Application of Sentiment Analysis},
    author  = {Hartmann, Jochen and Heitmann, Mark and Siebert, Christian
               and Schamp, Christina},
    journal = {International Journal of Research in Marketing},
    volume  = {40},
    number  = {1},
    pages   = {75--87},
    year    = {2023},
    doi     = {10.1016/j.ijresmar.2022.05.005},
}
```

---

## Summary Table

| # | Resource | Type | Year | Venue | License |
|---|---|---|---|---|---|
| 1 | dair-ai/emotion (CARER) | Dataset | 2018 | EMNLP | Research only |
| 2 | GoEmotions | Dataset | 2020 | ACL | Apache-2.0 |
| 3 | XLM-RoBERTa-base | Model | 2020 | ACL | MIT |
| 4 | Hartmann DistilRoBERTa | Model | 2022 | IJRM | Not specified |
