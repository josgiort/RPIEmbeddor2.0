
## Embedding Generation

The main file to generate the embeddings is ''extract_embeddings.py''. This works as a controller class.
In this file, only one kind of foundation model embeddings can be generated at a time. Therefore, one needs to uncomment the desired foundation model, and provide the unique sequences (be it RNA or protein), the desired number of subroutines to divide the generation routine (by default is 1/1, since generating all embeddings for the whole data in a single run of the file was possible in our computing resources), and the output folder for the generated embeddings. When run, the controller class calls the specific foundation model subclass from the folder ```embedders```.

Supported representations/embeddings include RNA-FM, ESM-2, ESM-C, V-ESM, LaMAR, RNAElectra, LC-PLM, and one-hot sequence representations.
