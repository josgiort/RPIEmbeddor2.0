# Data

The precomputed embeddings are not included in this repository because of their size. If needed, the Foundation models should be installed as per their corresponding repos and then in the folder ```scripts``` embeddings can be extracted (To run the embedding generation, the unique sequences, both RNA and protein, needs to be provided. Those are in the folder ```annotations```. Embeddings are generated per unique sequence).

Expected directory structure:

```text
data/
├── annotations/
├── interactions/
└── embeddings/
```

### Explanation:
 ```annotations``` folder is meant to contain the unique sequences of the datasets, these are needed to generate embeddings, since the embeddings are computed only on unique sequences.

 ```interactions``` folder is meant to contain the datasets. That includes different splits each having their corresponding, training subset, validation subset and test subset.

 ```embeddings``` folder is meant to contain the embeddings of unique sequences of the datasets. Embeddings are the input of the model to train/test and are referred to in the datasets.


The paths to these directories can be configured in the training and inference scripts.
