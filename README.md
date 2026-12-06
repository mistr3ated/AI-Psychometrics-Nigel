<img width="115" height="180" alt="Psychometrics.ai book cover" src="https://github.com/user-attachments/assets/93576aed-66b1-4e62-acfd-c03e72a7e0fb" />

# AI psychometrics: code for the book

I am a psychologist interested in how artificial intelligence can improve psychometric assessment. This repository holds the code for my free online book, [psychometrics.ai](https://psychometrics.ai). The aim is to understand deep learning models from the inside and to show how to use them for psychological measurement.

![How transformers are used across the life of a test](images/assessment-lifecycle.png)

The folders follow the six parts of the book. Each one links to the chapter it belongs to.

## Part 1: AI foundations

| Code | What it does | Chapter |
|---|---|---|
| [`encoder-minilm`](part1-foundations/encoder-minilm) | Decoupled reconstruction of the MiniLM sentence encoder, matched to the official model to high decimal precision | [Encoder architectures](https://psychometrics.ai/encoder-architectures) |
| [`decoder-gpt2`](part1-foundations/decoder-gpt2) | Decoupled reconstruction of the GPT-2 small decoder, matched to the official model to high decimal precision | [Decoder architectures](https://psychometrics.ai/decoder-architectures) |

## Part 2: How LLMs learn

| Code | What it does | Chapter |
|---|---|---|
| [`forward-pass`](part2-how-llms-learn/forward-pass) | Every number in the forward pass of a one-block GPT-2 style model, worked by hand and checked in code | [Forward pass](https://psychometrics.ai/toc/llms-forward-pass) |
| [`back-propagation`](part2-how-llms-learn/back-propagation) | The matching backward pass, checked against PyTorch autograd | [Back propagation](https://psychometrics.ai/llms-backpropagation) |
| [`optimization`](part2-how-llms-learn/optimization) | Weight updates with plain SGD, and the loss over 100 steps | [Optimization](https://psychometrics.ai/optimization) |
| [`seedling`](part2-how-llms-learn/seedling) | Seedling, an LLM written from the ground up (see below) | [Seedling](https://psychometrics.ai/llm-training) |

**Seedling** is a GPT-style language model written from scratch in PyTorch to show that psychologists can build and study their own LLMs.

- [**v1**](part2-how-llms-learn/seedling/v1) (released 7 July 2025): about 50 million parameters in a single script, validation loss 4.64. Kept exactly as first published; see also the `seedling-v1` release.
- [**v2**](part2-how-llms-learn/seedling/v2) (December 2026): about 124 million parameters, modular code with one file per chapter of the book, trained on a rented A100 for US$6.48, validation loss 3.36 (perplexity 29).

## Part 3: Psychometric AI methods & tools

| Code | What it does | Chapter |
|---|---|---|
| [`xai`](part3-methods-and-tools/xai) | Permutation test of which words drive an LLM's score of an interview answer | [XAI](https://psychometrics.ai/explainable-ai) |
| [`local-llm-ollama`](part3-methods-and-tools/local-llm-ollama) | Item generation with a local model (gpt-oss-20b in Ollama), contributed by Michael John Ilagan and Carl Falk | [Generating items via local LLMs](https://psychometrics.ai/local-llm-ollama) |
| [`rag-item-generation`](part3-methods-and-tools/rag-item-generation) | Retrieval augmented item generation from the IPIP item pool, with re-ranking | [RAG](https://psychometrics.ai/retrieval-augmented-generation) |
| [`zero-shot-scoring`](part3-methods-and-tools/zero-shot-scoring) | LLM scoring of the Hewlett ASAP-SAS data, re-running question 10 of Jiang and Bosch (2024) | [Zero and few-shot scoring](https://psychometrics.ai/zero-shot-llm-scoring) |

## Part 4: Psychometric AI hybrid analyses

| Code | What it does | Chapter |
|---|---|---|
| [`semantic-validity`](part4-hybrid-analyses/semantic-validity) | Moral foundations compared with personality, HDS and career anchors using embeddings | [Semantic validity](https://psychometrics.ai/semantic-validity) |
| [`pseudo-factor`](part4-hybrid-analyses/pseudo-factor) | Interactive sunburst plot of the moral foundations pseudo factor loadings | [Pseudo factor analysis](https://psychometrics.ai/pseudo-factor) |
| [`pseudo-invariance`](part4-hybrid-analyses/pseudo-invariance) | Configural, metric and scalar invariance checked from embeddings before any data are collected | [Pseudo invariance](https://psychometrics.ai/toc/llms-and-psychometric-bias) |
| [`frozen-embedding-scoring`](part4-hybrid-analyses/frozen-embedding-scoring) | Seven scoring heads on frozen sentence embeddings, compared on ASAP-SAS question 10 | [Frozen embedding scoring](https://psychometrics.ai/frozen-embedding-automated-scoring) |

## Part 5: End-to-end AI psychometric modeling

| Code | What it does | Chapter |
|---|---|---|
| [`npcr`](part5-end-to-end-models/npcr) | Neural pairwise contrastive regression for essay scoring, built from the paper | [NPCR](https://psychometrics.ai/neural-pairwise-contrastive-regression-essay-scoring) |
| [`arts`](part5-end-to-end-models/arts) | Autoregressive multi-trait essay scoring with T5, built from the paper | [ArTS](https://psychometrics.ai/auto-regressive-multi-trait-scoring) |
| [`qlora-decoder-scoring`](part5-end-to-end-models/qlora-decoder-scoring) | QLoRA fine-tuning of Phi-4-mini for essay scoring | [QLoRA scoring](https://psychometrics.ai/qlora-decoder-scoring) |

## Part 6: Advanced topics and critical perspectives

| Code | What it does | Chapter |
|---|---|---|
| [`negative-control`](part6-advanced-topics/negative-control) | Pseudo factor recovery as semantic signal is replaced step by step with noise | [Negative control](https://psychometrics.ai/negative-control) |

## Papers

Preprints and conference material referred to in the book are in [`papers`](papers): convex hulls for Likert scoring, free text factor analysis, pseudo intercepts, vision transformers for matrix reasoning item parameters, and the July 2026 European Conference on Personality presentation.

## Licensing

Book Content: The text, examples, and educational materials in this book are shared under a Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0). You're welcome to use the ideas, methods, and concepts in your own work, whether that's product development, internal tools, client services, or research. All I ask is that you don't sell or repackage this content as-is, and you credit psychometrics.ai when using it:

Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.

Software Code: All code examples, scripts, and software tools are licensed under the MIT License, allowing you to use, modify, and distribute them freely in both commercial and non-commercial projects.

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)
