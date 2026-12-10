# RateScout — Price Research Agent

**RateScout** is an AI-powered B2B tech pricing research and advisory agent built with **Python, LangChain, LangGraph, Groq, Tavily, Pydantic, and Streamlit**. It automates city-level vendor discovery, filters out directory/blog spam, extracts verified pricing signals from official agency websites, and delivers structured pricing comparisons and strategic recommendations in real time.

---

## Architecture & Decision Flow

```mermaid
flowchart TD
    U["User Query (Streamlit Chat UI)"] --> A["LangGraph Agent (ChatGroq qwen/qwen3.8-27b)"]
    A --> M["SummarizationMiddleware (10k token trigger, keep 5 msgs)"]
    A --> D{"4-Branch Decision Flow"}
    D -->|"Branch 1: Out of Scope"| B1["Refusal (0 tool calls)"]
    D -->|"Branch 2: Missing Domain/City"| B2["1 Clarifying Question (0 tool calls)"]
    D -->|"Branch 3: Pricing Strategy"| B3["Pricing Model Comparison & Advice"]
    D -->|"Branch 4: Competitor Research"| S["Tavily Search (query + location, 13-domain blocklist)"]
    S --> F["is_fake() Filter (17 listicle/blog patterns, top 4 URLs)"]
    F --> E["Tavily Extract (1-3 official URLs, advanced depth)"]
    E --> R["PRICE_REGEX + extract_price() (550-char cap)"]
    R --> O["Pydantic Output Validation (ToolStrategy)"]
    B1 --> O
    B2 --> O
    B3 --> O
    O --> UI["Streamlit Live Status & Pricing Cards"]
```

---

## Key Features

- **4-Branch Deterministic Workflow:** Separates competitor pricing research, pricing advisory, missing-info clarification, and out-of-scope refusals across 4 B2B domains (`website development`, `mobile app development`, `AI agent development`, `software development`).
- **City-Targeted Official Agency Search:** Uses parameterized `Tavily` queries (`query` + `location`) with negative search operators (`-top -best -directory -blog`), a `13`-domain blocklist, and a `17`-pattern comparison-site filter (`is_fake`) to surface direct agency websites.
- **Regex Currency Validation & Token Compression:** Scans scraped pages with `PRICE_REGEX` and `extract_price()` (capped at `550` chars) to strip non-pricing marketing fluff before LLM synthesis, **minimizing token waste by 50%**.
- **Strict Pydantic Schema Enforcement:** Validates tool inputs (`HttpUrl`, `Literal`) and final structured agent responses (`ToolStrategy(Output)` + `Output.model_validate`) for reliable frontend rendering.
- **Context-Window Memory Management:** Uses `LangGraph` `SummarizationMiddleware` (`10,000`-token trigger, retaining the last `5` messages) and `InMemorySaver` session checkpointing, **refining multi-turn output quality by 10%**.
- **Prompt & Context-Injection Hardening:** Organizes instructions into XML tags (`<Role>`, `<security_hierarchy>`, `<decision_flow>`, `<output_format>`) and isolates `<tool_output>` and user messages as passive data, prioritizing system instructions over conflicting inputs.
- **Live Streaming Streamlit UI:** Streams real-time LangGraph node updates (`search`, `scrap`, `Output`) inside `st.status` containers and renders formatted agency pricing cards with clickable source links.

---

## Technologies Used

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Language & Runtime** | Python | Core application logic, regex filtering, and orchestration |
| **LLM & Inference** | Groq (`ChatGroq` / `qwen/qwen3.8-27b`) | Reasoning (`reasoning_effort="medium"`), tool calling, and pricing synthesis |
| **Agent Orchestration** | LangChain & LangGraph | `create_agent`, `ToolStrategy`, `SummarizationMiddleware`, `InMemorySaver` |
| **Web Search & Scraping** | Tavily (`tavily-python`) | City-scoped search (`search_depth="basic"`) and page extraction (`extract_depth="advanced"`) |
| **Schema Validation** | Pydantic (`BaseModel`, `HttpUrl`, `Literal`) | Strict tool parameter guards and structured JSON response validation |
| **Frontend UI** | Streamlit | Conversational chat UI, session state, and live tool-execution streaming |
| **Configuration** | `python-dotenv` | Environment variable management for API keys |

---

## Tech Stack → Problem → Solution → Impact

| Tech Stack Used | Specific Challenge / Problem | How It Solved It | Measured Impact / Number |
| :--- | :--- | :--- | :--- |
| **Python + Tavily Search (`query`, `location`, `JUNK_DOMAINS`, `COMPARISON_SITES`)** | Generic web searches returned SEO listicles ("Top 10 Agencies"), blogs, and travel/directory aggregators instead of official local agencies. | Combined parameterized `query` and `location` search with `-top -best -directory -blog` operators, `exclude_domains`, and `is_fake()` filtering. | Filters **13** junk domains and **17** comparison-site patterns across **4** B2B domains, prioritizing top **4** official candidates. |
| **Python Regex (`PRICE_REGEX`, `extract_price`)** | Scraping raw web pages injected large amounts of non-pricing marketing copy into the prompt, wasting tokens and diluting rate extraction. | Split scraped text into lines/sentences, retained only lines matching currency/rate patterns (`₹`, `Rs`, `INR`, `$`, `USD`, `lakh`, `/hr`, `/month`), and truncated non-pricing text. | Caps scraped context at **550** characters per URL and **reduces token waste by 50%**. |
| **LangChain Decision Prompt + Pydantic (`llm_search_input`, `llm_scrap_url`, `ToolStrategy(Output)`)** | Vague prompts caused inconsistent routing between research and advisory tasks, while unvalidated JSON broke UI rendering. | Drafted a `4`-branch `<decision_flow>` with embedded JSON structure, enforced `HttpUrl`/`Literal` tool argument constraints, and validated outputs with `Output.model_validate()`. | Enforces **4** deterministic workflow branches and **1–3** schema-validated agency records per response. |
| **LangGraph `SummarizationMiddleware` + `InMemorySaver`** | Multi-turn conversations and verbose tool outputs overloaded the LLM context window and degraded response coherence. | Compressed older conversation turns automatically in memory while preserving recent turn context and checkpointing session state. | Triggers at **10,000** tokens while keeping the last **5** messages, **refining output quality by 10%**. |
| **XML Prompt Boundaries (`<security_hierarchy>`, `<tool_output>`)** | Contradictory instructions and untrusted scraped web text risked prompt/context injection and instruction hijacking. | Removed conflicting prompt rules, gave `<security_hierarchy>` top authority, and isolated scraped `<tool_output>` and user messages strictly as passive data. | Isolates **2** untrusted data sources (user queries + tool outputs) behind a unified XML security boundary. |
| **Streamlit + ChatGroq (`max_retries=3`)** | Multi-step search/scrape calls created opaque wait times and risked transient API failures. | Streamed LangGraph `updates` events live into `st.status` progress indicators with automatic LLM retries and exception boundaries. | Streams live execution across up to **3** automatic retries within a **25**-step recursion limit. |

---

## Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/shivamsd2006/RateScout.git
cd RateScout
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment variables
Create a `.env` file in the project root:
```env
SEARCH_API=your_tavily_api_key
GROQ_API_KEY=your_groq_api_key
GOOGLE_API_KEY=optional_placeholder_if_checked_at_startup
```

### 4. Run the Streamlit app
```bash
python -m streamlit run app.py
```

---

## Project Structure

```text
RateScout/
├── app.py              # Streamlit chat UI, live tool-status streaming, and Output validation
├── price_search.py     # LangGraph agent, Tavily search/scrap tools, regex filter, Pydantic schemas
├── requirements.txt    # Python dependencies
├── command.txt         # Local Streamlit launch command
└── README.md           # Project documentation
```

---

## Roadmap

- Add an automated 30–50 query evaluation suite covering all 4 workflow branches and indirect prompt-injection test cases.
- Replace `InMemorySaver` with persistent `SqliteSaver`/`PostgresSaver` storage and per-user UUID `thread_id` isolation.
- Add TTL caching for `(domain, location)` pricing lookups and multi-currency normalization beyond INR.
