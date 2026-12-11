# Project Overview: RAG Parser Evaluation App

## What It Does
The RAG Parser Evaluation App is a production-grade Retrieval-Augmented Generation (RAG) system designed to evaluate and compare the performance of different PDF parsing engines (Cohere, LlamaParse, and IBM Docling). It allows users to ingest complex PDFs, extract text and layout metadata, and query the resulting knowledge base using an autonomous LangGraph agent.

## Business Context & Target Audience
This tool is used by AI Engineers and Data Scientists to benchmark parsing strategies for complex documents (e.g., tables, figures, nested layouts). The goal is to determine which parser yields the highest quality context for the LLM to generate accurate answers. It serves as both an evaluation harness and a reference implementation for a secure, agentic RAG backend.

## Key Features
- **Multi-Parser Ingestion**: Upload PDFs and process them using Cohere Parse, LlamaParse, or local Docling.
- **Agentic Querying**: A LangGraph-powered reasoning agent (Planner → Retriever → Responder) handles multi-step user queries.
- **Enterprise Security**: NeMo Guardrails sit in front of the agent to block prompt injections, jailbreaks, and off-topic queries.
- **Side-by-Side Comparison**: A dedicated `/api/compare` endpoint and Streamlit UI for A/B testing parser performance on the exact same questions.
- **Production Readiness**: Integrated rate limiting (SlowAPI), structured logging (Logfire), and health probes.

## Current Status
The project is actively maintained. Recent updates include transitioning from ephemeral storage to a Dockerized Postgres (`pgvector`) instance, securing the backend with timeout configurations, restricting CORS, and adding CI pipelines.

## Known Issues / Tech Debt
- **Local Ephemeral File Storage**: The `backend/uploads` directory relies on the local disk. In a serverless cloud environment (e.g., Render, Railway), these will be wiped on restart. This must be refactored to use object storage like AWS S3.
- **Database Migrations**: The database schema is currently initialized via raw SQL (`ensure_schema` in `db.py`). A proper migration tool like Alembic is needed before deploying to production.
