# AI-Based Smart Farming Assistant & Community Grid

> B.Tech Computer Science Final Year Capstone Project (2026 Batch)

---

## 🌾 Project Overview
An end-to-end multimodal agricultural ecosystem designed for farmers operating in low-connectivity rural environments:
1. **Offline-First PWA (React 19 + Vite + Dexie.js + Workbox):** Accessible on low-cost smartphones with full offline capability.
2. **FastAPI Multi-Agent AI Backend:** 
   - **Soil & Crop Agent:** Merges ISRIC SoilGrids API + NASA POWER climatology + user N-P-K readings to drive Random Forest target crop recommendation.
   - **Plant Pathology Agent:** Runs MobileNetV2 CNN leaf disease classification with organic and chemical treatment advice.
   - **Subsidy & Finance RAG Agent:** Queries vectorized FAO manuals and government scheme PDFs with strict similarity distance cutoffs.
   - **Community Grid Geo-Agent:** Facilitates peer equipment rentals, seed exchanges, and labor sharing using MongoDB `2dsphere` geospatial indexing.

---

## 🚀 How to Run the Project

### 1. Run FastAPI Backend
```bash
cd backend
python -m venv venv
# On Windows PowerShell:
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app/main.py
```
> The API will start on `http://localhost:8000`. API docs available at `http://localhost:8000/docs`.

### 2. Run React PWA Frontend
```bash
cd frontend
npm install
npm run dev
```
> The PWA web application will start on `http://localhost:5173`.

---

## 📁 Repository Structure
```
agri bot/
├── backend/
│   ├── app/
│   │   ├── agents/          # CrewAI/LangGraph Multi-Agent Supervisor
│   │   ├── api/v1/          # FastAPI REST endpoints
│   │   ├── core/            # Settings & configuration
│   │   ├── models/          # Pydantic schemas
│   │   ├── services/        # DataEngine, Crop ML, MobileNetV2 CNN, RAG
│   │   └── main.py          # FastAPI Server entrypoint
│   └── requirements.txt
├── frontend/
│   ├── public/              # Web App Manifest & Service Worker assets
│   ├── src/
│   │   ├── components/      # CropPredictor, DiseaseClassifier, SubsidyFinder, CommunityGrid
│   │   ├── db/              # Dexie.js IndexedDB schema & sync queue
│   │   ├── services/        # Axios API client & network fallback handler
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   └── index.css        # Glassmorphism styling & Tailwind CSS
│   ├── package.json
│   └── vite.config.js       # Workbox PWA configuration
└── smart_farming_master_plan.md  # Architectural Blueprint & Defense Plan
```
