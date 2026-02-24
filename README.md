# NLP Tasks with Transformer Architectures

This repository contains the implementation for **Programming Assignment 2 (PA2)** of **UCSD CSE 256 (Winter 2026)**.

The project consists of three main tasks based on the Transformer architecture:

- **Part 1:** Transformer Encoder for speech segment classification  
- **Part 2:** Transformer Decoder for autoregressive language modeling  
- **Part 3:** Architectural exploration comparing **Mean Pooling** and **CLS Token Pooling** for sentence-level representation

---

## Project Structure

- `transformer.py`  
  Contains the implementation of all Transformer components, including:
  - Multi-head self-attention  
  - Masked (causal) self-attention  
  - Feedforward layers  
  - Encoder blocks  
  - Decoder blocks  

- `main.py`  
  Entry point for training and evaluation.  
  Supports running different tasks via command-line arguments.

- `dataset.py`  
  Implements dataset classes for both classification and language modeling tasks.

- `tokenizer.py`  
  Provides a simple word-level tokenizer using NLTK.

- `utilities.py`  
  Includes helper functions for sanity checks and visualization of attention maps.

- `speechesdataset/`  
  Contains training and test data for both classification and language modeling tasks.

- `part1/`, `part2/`, `part3/`  
  Contain result screenshots for:
  - Encoder classification training  
  - Decoder language model pretraining  
  - Architectural exploration experiments  

---

## Tasks Overview

### Part 1 – Encoder Classification
A Transformer encoder is trained jointly with a feedforward classifier to predict which politician delivered a given speech segment.

### Part 2 – Decoder Language Modeling
A GPT-style Transformer decoder is pretrained on a next-token prediction task using masked self-attention.

### Part 3 – Architectural Exploration
We compare two sentence representation methods for classification:

- **Mean Pooling:** averages token embeddings across the sequence  
- **CLS Token Pooling:** prepends a learnable CLS token and uses its embedding as the sentence representation  

---

## How to Run

Make sure you are inside the `PA2_code/` directory before running the commands below.

### Part 1 – Train Encoder for Classification
```
python main.py CLS
```
This trains the Transformer encoder jointly with a classifier and reports classification accuracy.

### Part 2 – Train Decoder for Language Modeling
```
python main.py LM
```
This pretrains the Transformer decoder and reports perplexity on the test sets.

### Part 3 - Architectural Exploration
```
python main.py EXP
```
This runs the classification task using CLS token pooling instead of mean pooling and compares the performance difference.
