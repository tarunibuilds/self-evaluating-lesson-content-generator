# Introduction to RAG

## What is RAG?

RAG stands for Retrieval-Augmented Generation. It is an architecture that combines a retriever with a generative language model to produce outputs that are grounded in an external corpus rather than relying solely on parametric knowledge.

## Why RAG matters

Large language models are prone to hallucination, and their knowledge is frozen at their training cutoff. RAG mitigates both issues by injecting relevant context into the prompt at inference time, retrieved from a vector database using embedding similarity search.

## How RAG works

1. The user's query is converted into an embedding using an embedding model.
2. This embedding is used to perform a similarity search against a vector database that stores chunks of the corpus as vectors.
3. The top-k most relevant chunks are retrieved and inserted into the context window along with the original query.
4. The LLM generates a response conditioned on this augmented context.

This pipeline allows the model to cite up-to-date, domain-specific information without retraining.

## Recap

RAG augments generation with retrieval, reducing hallucination and knowledge staleness by grounding outputs in an external corpus via vector similarity search.
