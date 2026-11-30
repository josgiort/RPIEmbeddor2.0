# Data

The precomputed embeddings are not included in this repository because of their size. If needed, the Foundation models should be installed as per their corresponding repos and then in the folder ```scripts``` embeddings can be extracted (To run the embedding generation the unique sequences, both RNA and protein, needs to be provided. Those are in the folder ```annotations```. Embeddings are generated per unique sequence).

[RNAInterAct: link]. [eCLIP dataset: how to obtain / contact]. Embeddings, checkpoints and logs are not included due to size.

The datasets, pretrained embeddings, checkpoints, and experiment logs are not included because of their size and possible redistribution constraints.

Expected directory structure:

```text
data/
├── annotations/
├── interactions/
└── embeddings/
```

The paths to these directories can be configured in the training and inference scripts.
