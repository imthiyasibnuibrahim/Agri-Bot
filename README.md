# Agri Bot — Offline-First Advisory PWA & RAG Knowledge System

Is a Progressive Web App (PWA) and Retrieval-Augmented Generation (RAG) assistant built to deliver reliable, advisory and automated doubt resolution to field users.

## Architecture & Key Features
- **Grounded RAG Knowledge Engine:** Built with **Python, FastAPI, LangChain, and ChromaDB** to retrieve verified domain documents and generate accurate, hallucination-resistant answers via LLM APIs.
- **Offline-First & Low-Bandwidth PWA:** Built with **React** and service-worker caching so core interfaces, saved advisories, and queued queries continue working in unstable rural network conditions.
- **External Telemetry Integrations:** Connects to real-time weather and soil REST APIs to enrich user queries with localized context.

## Tech Stack
- **Frontend:** React, JavaScript/TypeScript, PWA (Service Workers, Local Cache)
- **Backend & AI:** Python, FastAPI, LangChain, ChromaDB, LLM APIs
