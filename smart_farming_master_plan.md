# AI-Based Smart Farming Assistant & Community Grid
## Comprehensive Project Master Plan & Architectural Blueprint

---

### Executive Summary & Team Roles
This document serves as the master technical blueprint for the B.Tech Computer Science Final-Year Capstone Project: **"AI-Based Smart Farming Assistant & Community Grid"**. 

**Recommended Team Responsibility Matrix (4 Members):**
- **Member 1 (Data & ML Engineer - Tabular & Geospatial):** Data pipeline ingestion, ISRIC/NASA integration, Kaggle dataset training, Random Forest model export to ONNX.
- **Member 2 (Computer Vision Engineer):** PlantVillage dataset pipeline, MobileNetV2 transfer learning, hyperparameter tuning, model quantization (TFLite/ONNX Runtime Web).
- **Member 3 (Backend & Agent Architect):** FastAPI microservices, CrewAI/LangGraph multi-agent orchestration, RAG vector store setup, RAG hallucination guardrails.
- **Member 4 (Frontend & Offline PWA Specialist):** React/Vite PWA, IndexedDB/Dexie.js offline engine, Service Worker sync, MongoDB geospatial community grid UI.

---

## 1. THE DATA ENGINE: Heterogeneous Data Pipeline

### 1.1 Dataset Inventory & Agronomic Utility
| Dataset Name | Type / Format | Key Parameters / Features | Role in Platform |
| :--- | :--- | :--- | :--- |
| **Kaggle Precision Crop Recommendation** | Tabular (CSV) | Nitrogen (N), Phosphorus (P), Potassium (K), Temp, Humidity, pH, Rainfall | Multi-class crop prediction target |
| **ISRIC SoilGrids** | Raster (GeoTIFF) / REST API | Soil texture (sand/silt/clay), organic carbon, pH in H2O, CEC | Location-based soil profile backfilling |
| **NASA POWER Database** | Time-Series / API | Surface solar radiation, precipitation, max/min air temp (20-yr historical) | Local agro-climatic baseline mapping |
| **OpenWeatherMap API** | JSON API | Current temp, humidity, pressure, weather alerts, 7-day forecast | Real-time weather context injection |
| **PlantVillage Dataset** | Image (JPG, 54k+ samples) | 38 classes (14 crop species + healthy/diseased states) | Visual disease diagnosis model |
| **FAO Agronomic Repository** | Text / PDF / HTML | Soil management guides, crop yield benchmarks, Govt subsidy schemes | Knowledge base for RAG advice engine |

---

### 1.2 Ingestion, Cleaning & Standardization Protocol

```
+-----------------------------------------------------------------------------------+
|                                 DATA INGESTION                                    |
| +------------------+  +-------------------+  +------------------+  +------------+ |
| | Kaggle CSV Data  |  | ISRIC GeoTIFF/API |  | NASA POWER REST  |  | PlantVillage| |
| +--------+---------+  +---------+---------+  +--------+---------+  +-----+------+ |
+----------|----------------------|-------------------|------------------|----------+
           v                      v                   v                  v
+-----------------------------------------------------------------------------------+
|                           CLEANING & PREPROCESSING                                |
| - Missing Value Imputation (KNN Imputer for soil nutrients)                       |
| - Unit Standardization (°C, mm/day, g/kg -> %, mg/kg)                             |
| - Coordinate Alignment (EPSG:4326 WGS84 Geodetic datum)                           |
| - Image Normalization (RGB 224x224, Albumentations Augmentation)                   |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                               FEATURE MERGING ENGINE                              |
| Geospatial Lookup: [Latitude, Longitude] -> ISRIC Soil Props + NASA Climate Metrics |
| Concatenation with User-Input Soil N-P-K & pH -> Unified Agronomic Vector          |
+-----------------------------------------------------------------------------------+
                                          |
        +---------------------------------+---------------------------------+
        v                                 v                                 v
+---------------+                 +---------------+                 +---------------+
| Relational DB |                 | Object Storage|                 | Vector DB     |
| PostgreSQL/   |                 | MinIO / S3    |                 | Qdrant /      |
| PostGIS       |                 | (Augmented CV)|                 | ChromaDB      |
+---------------+                 +---------------+                 +---------------+
```

1. **Spatial Reference System (SRS) Harmonization:**
   - All spatial coordinates must be locked to **EPSG:4326 (WGS 84)**.
   - ISRIC SoilGrids raster layers (originally in Homolosine projection) are queried using point-in-polygon spatial REST calls or re-projected via `GDAL`/`rasterio` in Python.

2. **Unit & Scale Standardization:**
   - Soil Organic Carbon: ISRIC returns decigrams per kilogram ($dg/kg$). Converted to percentage ($\%$) by dividing by $10$.
   - Soil pH: ISRIC provides $pH \times 10$. Converted to standard pH scale by dividing by $10$.
   - Temperature: Convert Kelvin ($K$) from raw satellite feeds to Celsius ($^\circ C$).

3. **Data Quality & Imputation Strategy:**
   - **Tabular Data:** Outlier detection using Interquartile Range (IQR). Missing values in N-P-K or pH filled via `KNNImputer(n_neighbors=5)` trained on localized soil clusters.
   - **Image Data:** PlantVillage images undergo deduplication (perceptual hashing `imagehash`), background noise filtering, and auto-orienting. Split into **70% Train, 15% Validation, 15% Test** using stratified splitting to preserve class balance.

---

### 1.3 Feature Merging & Multi-Modal Storage Architecture

1. **Geospatial Feature Join Algorithm:**
   ```python
   # Conceptual Merge Logic
   def construct_field_profile(lat: float, lon: float, user_npk: dict) -> dict:
       soil_data = isric_api_client.get_soil_depth_profile(lat, lon) # Texture, pH, Organic Carbon
       climate_data = nasa_power_api.get_historical_climatology(lat, lon) # Avg rainfall, temp
       live_weather = openweather_api.get_forecast(lat, lon) # Current temp, 7-day rain forecast
       
       unified_vector = {
           "N": user_npk.get("N", soil_data["nitrogen_default"]),
           "P": user_npk.get("P", soil_data["phos_default"]),
           "K": user_npk.get("K", soil_data["potassium_default"]),
           "temperature": live_weather["temp_mean"],
           "humidity": live_weather["humidity_mean"],
           "ph": user_npk.get("pH", soil_data["ph_h2o"]),
           "rainfall": climate_data["annual_rainfall_mm"]
       }
       return unified_vector
   ```

2. **Storage Tiering Strategy:**
   - **Structured Relational Storage (PostgreSQL + PostGIS):** Stores farmer profiles, registered land boundaries (`GEOMETRY(Polygon, 4326)`), historical soil tests, and inference audit logs.
   - **Geospatial Document Storage (MongoDB 2dsphere):** Stores community grid items, equipment sharing posts, localized peer market listings with geospatial indices (`2dsphere`) for fast bounding-radius queries.
   - **Vector Database (Qdrant or ChromaDB):** Stores Chunked FAO documents, regional agricultural extension manuals, and government scheme/subsidy PDFs converted into 384-dimensional dense vectors (`bge-small-en-v1.5`).
   - **Object Storage (MinIO / S3):** Stores raw and annotated plant disease leaf images uploaded by users.

---

## 2. SYSTEM ARCHITECTURE & MULTI-AGENT ORCHESTRATION

### 2.1 System Architecture Diagram

```mermaid
graph TD
    subgraph Client Tier (Offline-First)
        PWA[React PWA - Vite]
        SW[Service Worker / Workbox]
        IDB[(IndexedDB / Dexie.js)]
        ONNX_WEB[ONNX Runtime Web - In-Browser Disease Classifier]
        PWA <--> SW
        SW <--> IDB
        PWA --> ONNX_WEB
    end

    subgraph Gateway & Orchestration Tier
        API[FastAPI Gateway]
        ORCH[Agent Orchestrator - CrewAI / LangGraph]
        PWA -- HTTPS / WebSockets --> API
        API --> ORCH
    end

    subgraph Specialist Microservice Agents
        AGENT_SOIL[Soil & Crop Agent - LLM + Random Forest]
        AGENT_CV[Pathology Agent - MobileNetV2]
        AGENT_RAG[Agronomic & Subsidy RAG Agent]
        AGENT_GEO[Community Grid Geo-Agent]

        ORCH --> AGENT_SOIL
        ORCH --> AGENT_CV
        ORCH --> AGENT_RAG
        ORCH --> AGENT_GEO
    end

    subgraph Data & Execution Tier
        RF_MODEL[(Random Forest ONNX Model)]
        CNN_MODEL[(MobileNetV2 Model)]
        VEC_DB[(Qdrant Vector DB - FAO & Subsidies)]
        PG_DB[(PostgreSQL + PostGIS)]
        MONGO_DB[(MongoDB 2dsphere - Community Grid)]

        AGENT_SOIL --> RF_MODEL
        AGENT_CV --> CNN_MODEL
        AGENT_RAG --> VEC_DB
        AGENT_GEO --> MONGO_DB
        ORCH --> PG_DB
    end
```

---

### 2.2 Multi-Agent Orchestration Flow

The system employs a **Supervisor Routing Pattern** implemented using **CrewAI** or **LangGraph**:

1. **Intent Classifier / Supervisor Agent:**
   Receives the farmer's prompt (e.g., text or voice input in regional language) or structured request payload. Decides which specialized agent(s) need to execute.

2. **Specialized Agents Breakdown:**
   - **Soil & Crop Recommendation Agent:** Takes N-P-K, pH, and geotagged climate metrics. Calls the Scikit-learn/ONNX Random Forest model for raw crop suitability probabilities. The LLM then converts raw probabilities into natural language agronomic advice.
   - **Disease Diagnosis Agent:** Receives leaf images. Runs MobileNetV2 inference to identify disease class, confidence score, and triggers treatment remedies.
   - **Subsidy & Financial Advice Agent (RAG):** Extracts user's region, land size, and crop type. Queries vector store for relevant state/national agricultural subsidy schemes, returning exact eligibility rules and steps.
   - **Community Grid Geo-Agent:** Queries MongoDB for nearby farmers selling/renting equipment or sharing surplus yield within a user-defined radius (e.g., 10 km).

3. **Inter-Agent Payload Format & Execution:**
   ```json
   {
     "request_id": "req_8f92a110",
     "farmer_id": "usr_4021",
     "location": {"lat": 11.0168, "lon": 76.9558},
     "intent": "CROP_AND_FINANCE_ADVICE",
     "agent_pipeline": ["SOIL_CROP_AGENT", "FINANCE_RAG_AGENT"],
     "execution_mode": "PARALLEL",
     "output_language": "ta"
   }
   ```

---

## 3. BEGINNER-FRIENDLY IMPLEMENTATION ROADMAP (8-MONTH TIMELINE)

### 3.1 8-Month Sprint Schedule

```
Month 1: Requirement Gathering & System Architecture Setup
Month 2: Data Pipeline Engine (ISRIC, NASA, Kaggle, PlantVillage Cleaning)
Month 3: Model Training (Random Forest + MobileNetV2 CNN Fine-Tuning)
Month 4: Vector Store & RAG Pipeline Setup (FAO PDFs & Subsidy Data)
Month 5: Backend API Microservices & CrewAI Agent Integration
Month 6: React PWA Frontend Development (IndexedDB + Offline Workbox)
Month 7: MongoDB Community Grid Geospatial Setup & End-to-End Integration
Month 8: System Optimization, Latency Testing, Viva/Defense Prep & Report
```

---

### 3.2 Detailed Phase Execution Plan

#### Month 1–2: Foundation & Data Pipeline
- **Goal:** Set up git repository, environment configurations, and ingestion scripts for Kaggle, ISRIC, NASA POWER, and PlantVillage.
- **Low-Code / AI Tools:** Use **Cursor** to rapidly draft Python scraping and `pandas`/`geopandas` ETL pipeline code.

#### Month 3–4: AI/ML Model Training & Quantization
- **Goal:** Train Random Forest Classifier for crop recommendation ($>95\%$ target accuracy). Fine-tune MobileNetV2 for disease classification ($>92\%$ target accuracy).
- **Deliverables:** `.onnx` and `.tflite` model artifacts saved for both backend and client-side execution.

#### Month 5: Multi-Agent Backend Development
- **Goal:** Implement FastAPI endpoints and CrewAI agents. Integrate ChromaDB/Qdrant vector store with embeddings.
- **Low-Code / AI Tools:** Use **CrewAI** framework for declarative agent definitions.

#### Month 6–7: Offline-First PWA & Community Grid
- **Goal:** Build React frontend using Vite, TailwindCSS, Dexie.js, and Service Workers. Implement MongoDB `2dsphere` index for location-based community sharing.
- **Low-Code / AI Tools:** Use **v0.dev** or **Cursor** for generating responsive React UI components.

#### Month 8: Verification, Risk Mitigation & Viva Prep
- **Goal:** Conduct end-to-end integration tests, load testing, offline synchronization validation, complete project documentation, and slide deck for defense.

---

### 3.3 Theoretical & Algorithmic Concepts for Viva/Defense

To score top marks during your viva/defense, you must be able to explain the core computer science principles beneath the AI tools used:

1. **Random Forest Classifier (Crop Recommendation):**
   - *Theory:* An ensemble learning algorithm using **Bagging (Bootstrap Aggregating)** and random feature selection over decision trees.
   - *Key Equation (Gini Impurity):*
     $$I_G(p) = 1 - \sum_{i=1}^{J} p_i^2$$
   - *Why it fits:* Prevents overfitting on soil nutrient data compared to a single decision tree.

2. **MobileNetV2 Convolutional Neural Network (Disease Detection):**
   - *Theory:* Modern lightweight CNN architecture using **Depthwise Separable Convolutions** and **Inverted Residual Blocks with Linear Bottlenecks**.
   - *Key Mechanism:* Splits standard convolution ($D_K \times D_K \times M \times N$) into a **Depthwise Convolution** ($D_K \times D_K \times M$) followed by a **Pointwise Convolution** ($1 \times 1 \times M \times N$). Reduces computational cost by $\sim 8-9 \times$ with minimal loss in accuracy.

3. **Retrieval-Augmented Generation (RAG Pipeline):**
   - *Theory:* Overcomes LLM knowledge cutoff and hallucinations by conditioning generation on retrieved external vector context.
   - *Key Equation (Cosine Similarity for Vector Retrieval):*
     $$\text{Similarity}(A, B) = \frac{A \cdot B}{\|A\| \|B\|} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \sqrt{\sum_{i=1}^{n} B_i^2}}$$

4. **Service Worker Lifecycle & Offline Synchronization:**
   - *Theory:* Progressive Web Apps run a script in the background separate from the webpage thread.
   - *Sync Engine:* When offline, HTTP POST requests are intercepted and serialized into **IndexedDB**. The Service Worker listens for the browser's `online` event (via `Background Sync API`), pulling queued requests from IndexedDB and sending them to the FastAPI backend idempotently.

---

## 4. TECHNOLOGY STACK SPECIFICATION (2026 EDITION)

### 4.1 Technology Matrix
| Layer | Core Technologies | Justification & Libraries |
| :--- | :--- | :--- |
| **Frontend Framework** | React 19 + Vite | Fast build times, modern JSX transformation, low footprint. |
| **Styling & Components** | TailwindCSS + Shadcn UI | Accessible, highly customized, responsive mobile design. |
| **Offline Engine** | Workbox + Dexie.js (IndexedDB) | Robust Service Worker abstraction and clean reactive IndexedDB wrapper. |
| **Client ML Inference** | ONNX Runtime Web | Executes quantized CNN models directly inside browser WebAssembly/WebGL context. |
| **Backend API Gateway** | FastAPI (Python 3.11+) | Async native, high throughput, automatic OpenAPI documentation, Pydantic v2 validation. |
| **Agent Framework** | CrewAI / LangGraph | Structured multi-agent role definition, tool routing, state graphs. |
| **CV Training Framework** | PyTorch / torchvision | Industry standard for deep learning transfer learning & ONNX export. |
| **RAG Pipeline** | LlamaIndex / LangChain | Document parsing, chunking (`RecursiveCharacterTextSplitter`), and embedding pipeline. |
| **Embedding Model** | `bge-small-en-v1.5` / `all-MiniLM-L6-v2` | Lightweight 384-dim dense embeddings, fast CPU inference. |
| **Vector Database** | Qdrant / ChromaDB | High HNSW indexing speed, low memory overhead, metadata filtering. |
| **Primary Relational DB** | PostgreSQL + PostGIS | Enterprise spatial queries (`ST_DWithin`, `ST_Contains`) for land boundaries. |
| **Community Grid DB** | MongoDB (Geospatial) | `2dsphere` spatial indexing for fast JSON document queries on equipment & market listings. |

---

## 5. RISK MITIGATION & ARCHITECTURAL SOLUTIONS

### Risk 1: High Latency & Edge Network Connectivity Failures in Rural Areas
- **Context:** Farmers often operate in 2G/3G zones or complete dead zones where real-time API calls to cloud backend fail.
- **Concrete Solution:**
  1. **Hybrid Execution Tier:** Deploy lightweight quantized models (`diseases_mobilenetv2_int8.onnx`, size $\sim 4$ MB) directly to the browser storage via PWA caching.
  2. **Browser Execution:** When offline, the React PWA uses **ONNX Runtime Web** with WebGL acceleration to perform leaf disease diagnosis locally without network calls.
  3. **Queueing Engine:** Non-critical data (soil logs, community posts) are stored in Dexie.js with a sync status flag (`sync_status: 'PENDING'`). Upon network reconnection, a background sync process flushes the transaction queue to FastAPI.

---

### Risk 2: LLM Hallucinations in Agronomic & Financial Advice
- **Context:** Large Language Models can fabricate non-existent government subsidies or suggest incorrect chemical pesticide dosages, causing severe crop failure or financial loss.
- **Concrete Solution:**
  1. **Strict Context Enclosure Prompting:** Force the LLM to rely *exclusively* on retrieved RAG documents.
     ```
     System Prompt: You are a certified agronomist. Answer the farmer's question ONLY using the context provided below. If the answer cannot be derived directly from the context, respond with "I do not have verified official information regarding this issue." DO NOT use outside knowledge.
     ```
  2. **Vector Similarity Distance Cutoff:** Set a minimum cosine similarity threshold ($\ge 0.78$) for retrieved chunks. If no vector meets the cutoff, skip generation and present raw curated contacts for local agriculture offices.
  3. **NeMo Guardrails Integration:** Implement Programmable Guardrails to inspect input/output text against chemical safety threshold rules.

---

### Risk 3: Offline Data Synchronization Collisions in Community Grid
- **Context:** Two farmers modify an equipment rental status or post identical listings while offline, causing primary key collisions or race conditions when syncing back to MongoDB.
- **Concrete Solution:**
  1. **UUIDv4 Client ID Generation:** Never use auto-incrementing integer IDs on the client side. Generate globally unique UUIDs (`crypto.randomUUID()`) inside IndexedDB.
  2. **Event-Sourced Event Store with Last-Write-Wins (LWW):** Attach UTC microsecond timestamps (`created_at`, `client_timestamp`) to every offline operation.
  3. **Backend Idempotency Handler:**
     ```python
     @router.post("/api/v1/community/sync")
     async def sync_offline_events(events: List[OfflineEvent], db: AsyncIOMotorClient):
         for event in events:
             existing = await db.grid_items.find_one({"uuid": event.uuid})
             if not existing or event.client_timestamp > existing["client_timestamp"]:
                 await db.grid_items.replace_one({"uuid": event.uuid}, event.dict(), upsert=True)
     ```

---

### Summary Checklist for Capstone Project Defense
- [x] Clear division of work across all 4 team members.
- [x] Multi-agent system defined with specific inputs/outputs per agent.
- [x] Hybrid ML strategy (Cloud FastAPI inference + Client-side ONNX Runtime Web).
- [x] Grounded RAG architecture with hallucination guardrails.
- [x] Mathematical and architectural readiness for Viva questioning.
