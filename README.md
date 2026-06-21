# Secure Docker Sandbox & AI Data Scientist Engine

A highly concurrent, real-time streaming web platform that acts as an **AI Data Scientist**. Users can upload datasets and chat with an LLM-backed agent (via LangGraph) that executes python code (`pandas`, `numpy`, `matplotlib`) securely in resource-limited, isolated Docker container sandboxes, streaming thoughts and generated plot visualizations back instantly.

---

## Architecture Block Diagram

The diagram below details the real-time workflow, WebSocket message paths, shared volume mount points, and pool replenishment loops:

```mermaid
graph TD
    subgraph Frontend [Web Control Center]
        UI[index.html - HTML/JS/CSS]
        WS_Client[WebSocket Client]
        Upload_Client[Multipart Upload Client]
    end

    subgraph Backend [FastAPI Backend Server]
        API_Server[main.py - FastAPI Application]
        Router[WebSocket & HTTP Routers]
        Agent[LangGraph Agent Executor / Simulation]
        PoolManager[sandbox_pool_manager.py - SandboxPoolManager]
        ContainerQueue[asyncio.Queue - Capacity: 3]
        ReplenishWorker[task_replenish_pool - Background Replenisher]
        SharedFolder[Local shared_data/ folder]
    end

    subgraph Docker [Docker Daemon Host]
        ContainerPool[Pre-started Warm Containers]
        C1[Sandbox 1 - agent-data-image]
        C2[Sandbox 2 - agent-data-image]
        C3[Sandbox 3 - agent-data-image]
    end

    UI -->|1. CSV Upload| Upload_Client
    Upload_Client -->|POST /upload| Router
    Router -->|Save to| SharedFolder

    UI -->|2. Prompt User Query| WS_Client
    WS_Client -->|ws:///ws/chat| Router
    Router -->|Delegate Task| Agent
    Agent -->|3. Call execute_secure_python| PoolManager
    PoolManager -->|4. Pop Warm Container| ContainerQueue
    ContainerQueue -->|Acquire| C1
    
    C1 -->|5. Mount Volume /mnt/data| SharedFolder
    C1 -->|6. Run pandas/matplotlib| C1
    C1 -->|7. Write output.png| SharedFolder
    
    PoolManager -->|8. Clean up & Stop| C1
    PoolManager -->|9. Trigger Replenish Signal| ReplenishWorker
    ReplenishWorker -->|10. Provision New Container| ContainerPool
    ContainerPool -->|Push back| ContainerQueue
    
    Router -->|11. Convert output.png to Base64| SharedFolder
    Router -->|12. Stream Thoughts & Chart| WS_Client
```

---

## Key Features

1. **Warm Pool Provisioning (`SandboxPoolManager`):** Keeps a configurable pool (default: 3) of pre-started, idle containers ready to run code. This eliminates cold start latency (0ms wait time for container startup).
2. **Asynchronous Background Replenisher:** When a container is consumed, a background worker uses thread-offloaded Docker API calls (`asyncio.to_thread`) to build and start a replacement sandbox in the background without blocking the Python event loop.
3. **Data Science Tooling:** Uses a custom Docker image (`agent-data-image` built via `Dockerfile.data`) with pre-installed `pandas`, `numpy`, and `matplotlib`.
4. **Volume Mount Binding:** Integrates standard Docker volume configurations to mount host directories (`./shared_data`) directly into the sandboxes (`/mnt/data`).
5. **Vibrant Live UI:** Responsive, glassmorphic dark interface displaying token-by-token thought streaming, code terminals, sandbox logs, and inline plot renders.
6. **Robust Error Handling:** Strict try-catch and task cancellation callbacks clean up container footprints and prevent zombie containers from leaking.

---

## Security Hardening Settings

To run untrusted AI-generated code securely, each container is strictly sandboxed with the following constraints:
* **Memory Cap:** Limited to exactly **64 MB** of RAM (`mem_limit="64m"`).
* **CPU Throttle:** Throttled to **10% of a single core** (`nano_cpus=100000000`).
* **Network Block:** Completely isolated network stack (`network_mode="none"`).
* **Privilege Reduction:** Drops all Linux kernel capabilities (`cap_drop=["ALL"]`) to prevent privilege escalation.

---

## File Structure

```text
├── Dockerfile.data            # Docker recipe for the AI Data Scientist image
├── README.md                  # System architecture and documentation
├── docker_sandbox.py          # Sequential sandbox lifecycle verification script
├── index.html                 # Frontend Control Center dashboard
├── main.py                    # FastAPI server, endpoints, and LangGraph flow
├── sandbox_pool_manager.py    # Warm container pool manager logic
├── shared_data/               # Shared folder mounted inside containers (datasets & plots)
└── venv/                      # Local Python virtual environment (ignored)
```

---

## Quick Start

### 1. Prerequisites
Ensure you have Python 3.11+ and **Docker Desktop** installed and running on your host machine.

### 2. Installation
Clone the repository, initialize the virtual environment, and install dependencies:
```bash
python3 -m venv venv
source venv/bin/activate
pip install fastapi uvicorn websockets langchain-core langgraph langchain-openai langchain-google-genai python-multipart docker
```

### 3. Setup LLM Keys (Optional)
If you have an OpenAI or Gemini API key, export it to enable the real LLM-backed agent. Otherwise, the system automatically falls back to an interactive simulated agent running actual code on your Docker engine:
```bash
export OPENAI_API_KEY="your-api-key"
# or
export GEMINI_API_KEY="your-api-key"
```

### 4. Run the Platform
Start the FastAPI server:
```bash
python main.py
```
Upon startup, the server will check for `agent-data-image`, compile it from `Dockerfile.data` if missing, spin up 3 warm sandboxes, and launch the web server.

### 5. Access the Control Center
Open your browser and navigate to:
```text
http://localhost:8000/
```
Upload a CSV file using the **"Upload CSV"** button, select a query or type custom prompts, and watch the agent perform data analytics and render charts in real-time.
