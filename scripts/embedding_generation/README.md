
## Embedding Generation

The main file to generate the embeddings is ''extract_embeddings.py''. This works as a controller class.
In this file, only one kind of foundation model embeddings can be generated at a time. Therefore one needs to uncomment the desired foundation model, and provide the unique sequences (be it RNA or protein) and the output folder for the generated embeddings.

Supported representations/embeddings include RNA-FM, ESM-2, ESM-C, V-ESM, LaMAR, RNAElectra, LC-PLM, and one-hot sequence representations.
