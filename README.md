# Hidden Markov Model for DNA Sequence Analysis

## Introduction

This project is an implementation of a Hidden Markov Model (HMM) for DNA sequence analysis, made from scratch without using libraries, with a focus on identifying GC-rich regions. In addition to exploring a biologically relevant application, one of my main goals with this project was to demonstrate mathematical proficiency by directly implementing the probabilistic foundations of an HMM rather than relying on prebuilt libraries.

The model mainly uses core concepts from probability and linear algebra, including state transition matrices, emission probabilities, normalization by scaling, forward–backward inference, and Viterbi decoding. By building each component manually, this project helps show both my interest in computational biology and my comfort working with mathematically grounded models.

This version (V2) expands on an earlier prototype by incorporating some new quantitative evaluation metrics (Precision, Recall, F1 score), posterior state probabilities, log-likelihood convergence tracking, and larger scale testing on 50,000 bp synthetic sequences. These additions were made to move the project a little beyond basic correctness and toward model interpretability, validation, and analytical rigor, while still keeping the things readable and within my extent of knowledge, although, I did have to learn some new tricks and concepts to get this project to where it presently is.

Overall, this project aims to balance theory, implementation, and visualization, functioning both as a learning exercise and a practical example of applying mathematical models to biological data.

## How to Use

Run the script from the command line:

```
python HMM.py your_sequence.fasta
```
CHANGE THE 'your_sequence.fasta' TO THE NAME OF YOUR FASTA FILE. ALSO MAKE SURE ITS IN THE SAME DIRECTORY AS THE PYTHON FILE.

If no FASTA file is provided, the program automatically generates a 50,000 bp synthetic DNA sequence with planted GC-rich regions and runs the analysis.

**Assumptions:**
* One sequence per FASTA file
* Standard DNA bases (A, T, G, C)
* Python 3.x

## How It Works

1. **Input** – Reads a FASTA sequence or generates synthetic DNA with known GC-rich regions.
2. **Encoding** – Maps bases to binary observations (AT → 0, GC → 1).
3. **Training** – Trains a two-state HMM using the Baum–Welch algorithm and tracks log-likelihood convergence.
4. **Inference** – Uses Viterbi decoding and posterior probabilities to infer GC-rich regions.
5. **Evaluation** – Reports Accuracy, Precision, Recall, and F1 score when ground truth is available.
6. **Visualization** – Produces multi-panel plots summarizing sequence properties and model behavior.

## Output

Running the script produces:

* **Console output**
   * Precision, Accuracy (only for synthetic data), Recall, and, F1 score
   * Base pair level detection statistics
* **`hmm_results.png`**
   * GC content across the sequence
   * HMM state predictions with detected GC-rich regions
   * Log-likelihood convergence during training
   * Posterior probability of the GC-rich state

## Dependencies

* Python 3.x (I think pretty much any newer python version should work)
* NumPy
* Matplotlib


## Limitations & Future Improvements

* Uses a simplified binary AT/GC observation model - Can be improved by going beyond standard AT/GC encoding to nucleotide-level or k-mer emissions.
* Not optimized for whole-genome–scale data - Improve efficiency to accomodate for this.
* Future improvements could include features like richer emission models, additional states, improved scalability, and validation on real annotated genomes.