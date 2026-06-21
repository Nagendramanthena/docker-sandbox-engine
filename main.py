import asyncio
import base64
import os
import sys
import shutil
import glob
from contextlib import asynccontextmanager
from typing import Dict, Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles

import docker
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.prebuilt import create_react_agent

# Import our SandboxPoolManager
from sandbox_pool_manager import SandboxPoolManager

shared_data_dir = "./shared_data"

# Ensure the shared data directory exists on the host before containers start
os.makedirs(shared_data_dir, exist_ok=True)

# Initialize the global pool manager using our custom agent-data-image
pool_manager = SandboxPoolManager(
    capacity=3, 
    image_name="agent-data-image",
    shared_data_dir=shared_data_dir
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages the lifecycle of the FastAPI application.
    Checks/builds the agent-data-image, initializes the pool on startup, and closes it on shutdown.
    """
    client = docker.from_env()
    try:
        print("[Image] Checking for agent-data-image...")
        client.images.get("agent-data-image")
        print("[Image] Found existing agent-data-image.")
    except docker.errors.ImageNotFound:
        print("[Image] agent-data-image not found. Building from Dockerfile.data (this may take 1-2 minutes)...")
        # Build the image from Dockerfile.data
        await asyncio.to_thread(
            client.images.build,
            path=".",
            dockerfile="Dockerfile.data",
            tag="agent-data-image"
        )
        print("[Image] Successfully built agent-data-image.")
        
    await pool_manager.initialize()
    yield
    await pool_manager.close()

app = FastAPI(lifespan=lifespan)

# Define the secure tool
@tool
def execute_secure_python(code: str) -> str:
    """
    Executes a snippet of Python code in a highly secure, resource-constrained sandbox container.
    The container mounts a shared folder to /mnt/data containing user datasets.
    """
    loop = asyncio.get_event_loop()
    if loop.is_running():
        return asyncio.run_coroutine_threadsafe(async_execute_secure_python(code), loop).result()
    else:
        return asyncio.run(async_execute_secure_python(code))

async def async_execute_secure_python(code: str) -> str:
    """
    Acquires a container from the pool, writes the Python script via base64, 
    runs it, and cleans up the container.
    """
    container = await pool_manager.acquire_sandbox()
    try:
        # Base64 encode code to write it cleanly without escaping issues
        encoded_code = base64.b64encode(code.encode("utf-8")).decode("utf-8")
        write_cmd = f"sh -c 'echo {encoded_code} | base64 -d > /tmp/script.py'"
        
        # Write script
        await asyncio.to_thread(container.exec_run, write_cmd)
        
        # Execute script
        run_cmd = "python3 /tmp/script.py"
        exec_res = await asyncio.to_thread(container.exec_run, run_cmd)
        
        # Read stdout/stderr
        output = exec_res.output.decode("utf-8", errors="ignore")
        return output if output.strip() else "[Execution finished with no stdout output]"
    except Exception as e:
        return f"Execution Error: {e}"
    finally:
        await pool_manager._cleanup_container_async(container)


# Add file upload route to save files to `./shared_data`
@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Receives a multipart file upload and saves it to the local `./shared_data` folder
    which is mounted into the active Docker sandbox.
    """
    try:
        # Ensure name contains no path traversal hacks
        filename = os.path.basename(file.filename)
        dest_path = os.path.join(shared_data_dir, filename)
        
        with open(dest_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        print(f"[Upload] File successfully saved to shared volume: {filename}")
        return {"status": "success", "filename": filename}
    except Exception as e:
        print(f"[Upload] Error writing upload: {e}")
        return {"status": "error", "message": str(e)}


# Helper function to check and stream output.png from shared_data directory
async def check_and_stream_chart(websocket: WebSocket):
    chart_path = os.path.join(shared_data_dir, "output.png")
    if os.path.exists(chart_path):
        print("[Chart] Found generated output.png on shared volume. Streaming...")
        try:
            # Wait a split second to ensure files are fully flushed
            await asyncio.sleep(0.2)
            with open(chart_path, "rb") as image_file:
                b64_data = base64.b64encode(image_file.read()).decode("utf-8")
                
            await websocket.send_json({
                "type": "image",
                "data": b64_data
            })
            # Remove the file immediately so it doesn't persist across runs
            os.remove(chart_path)
            print("[Chart] Base64 stream sent. Image removed from shared directory.")
        except Exception as e:
            print(f"[Chart] Error streaming chart image: {e}", file=sys.stderr)


# Determine if we have real API keys configured
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
HAS_REAL_KEYS = bool(OPENAI_KEY or GEMINI_KEY)

# Real Agent setup if keys exist
agent_executor = None
# System instructions telling the model about data location /mnt/data and chart output
system_prompt = (
    "You are an expert AI Data Scientist working in a secure Python sandbox.\n"
    "The user's uploaded datasets are located at '/mnt/data/'. When the user asks you to analyze a file, "
    "you should look for it inside '/mnt/data/<filename>'. You have pandas, numpy, and matplotlib pre-installed.\n"
    "If the user asks you to plot or visualize data, write a python script that saves the generated chart "
    "as an image at '/mnt/data/output.png' using matplotlib. DO NOT call plt.show() or try to open windows, "
    "as this is a headless environment."
)

if HAS_REAL_KEYS:
    try:
        if GEMINI_KEY:
            from langchain_google_genai import ChatGoogleGenAI
            model = ChatGoogleGenAI(model="gemini-2.5-flash")
        else:
            from langchain_openai import ChatOpenAI
            model = ChatOpenAI(model="gpt-4o-mini")
        
        # Prebuilt react agent with our secure tool and system prompt
        agent_executor = create_react_agent(
            model, 
            tools=[execute_secure_python],
            state_modifier=system_prompt
        )
        print("[Agent] Initialized real LLM-backed React agent with data scientist prompt.")
    except Exception as e:
        print(f"[Agent] Failed to construct real agent: {e}. Falling back to simulation.", file=sys.stderr)
        HAS_REAL_KEYS = False


async def run_simulated_agent(user_message: str, websocket: WebSocket):
    """
    A simulated agent execution flow that replicates thought streaming, tool calling, 
    and output rendering, executing actual Python code inside our Docker sandbox.
    """
    # 1. Stream thoughts
    thoughts = [
        "Analyzing request... ",
        "I need to run Python code to solve this request securely inside an isolated sandbox.",
        "Generating the Python script structure... ",
        "Writing code... Ready."
    ]
    for thought in thoughts:
        await websocket.send_json({"type": "thought", "content": thought + "\n"})
        await asyncio.sleep(0.4)
        
    # Check if a user uploaded any CSV file recently
    csv_files = glob.glob(os.path.join(shared_data_dir, "*.csv"))
    filename = None
    if csv_files:
        filename = os.path.basename(max(csv_files, key=os.path.getmtime))
        
    if filename:
        print(f"[Simulated Agent] Found uploaded data file: {filename}")
        code = (
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "import os\n\n"
            f"csv_path = '/mnt/data/{filename}'\n"
            "print(f'Loading dataset from {csv_path}...')\n"
            "df = pd.read_csv(csv_path)\n"
            "print('Dataset shape:', df.shape)\n"
            "print('\\nDataset columns:', df.columns.tolist())\n"
            "print('\\nFirst 3 rows:')\n"
            "print(df.head(3))\n"
            "print('\\nSummary statistics:')\n"
            "print(df.describe())\n\n"
            "# Generate a plot and save to /mnt/data/output.png\n"
            "print('Generating plot and saving to /mnt/data/output.png...')\n"
            "plt.figure(figsize=(10, 6))\n"
            "num_cols = df.select_dtypes(include=['number']).columns\n"
            "if len(num_cols) > 0:\n"
            "    col_to_plot = num_cols[0]\n"
            "    df[col_to_plot].plot(kind='line', marker='o', color='purple')\n"
            "    plt.title(f'Line Plot of {col_to_plot}')\n"
            "    plt.ylabel(col_to_plot)\n"
            "else:\n"
            "    df.head(10).plot(kind='bar')\n"
            "    plt.title('Bar Chart of Data Sample')\n"
            "plt.tight_layout()\n"
            "plt.savefig('/mnt/data/output.png')\n"
            "print('Plot saved successfully.')\n"
        )
    else:
        # Default computation generating synthetic data
        code = (
            "import pandas as pd\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n\n"
            "print('No user CSV found. Creating a synthetic sales dataset...')\n"
            "dates = pd.date_range(start='2026-01-01', periods=10, freq='D')\n"
            "sales = [100, 120, 150, 110, 170, 200, 180, 220, 250, 240]\n"
            "df = pd.DataFrame({'Date': dates, 'Sales': sales})\n"
            "df.set_index('Date', inplace=True)\n"
            "print(df)\n\n"
            "print('Generating plot and saving to /mnt/data/output.png...')\n"
            "plt.figure(figsize=(10, 5))\n"
            "plt.plot(df.index, df['Sales'], color='blue', marker='o', linewidth=2)\n"
            "plt.title('Synthetic Daily Sales Trend')\n"
            "plt.xlabel('Date')\n"
            "plt.ylabel('Sales Volume')\n"
            "plt.grid(True, linestyle='--', alpha=0.5)\n"
            "plt.tight_layout()\n"
            "plt.savefig('/mnt/data/output.png')\n"
            "print('Plot saved successfully.')\n"
        )

    # 2. Decide to call the execute_secure_python tool
    await websocket.send_json({
        "type": "tool_start",
        "tool": "execute_secure_python",
        "code": code
    })
    
    await asyncio.sleep(1.0)
    
    # Run the code inside the actual Docker pool sandbox!
    print(f"[Simulated Agent] Executing script on sandbox...")
    output = await async_execute_secure_python(code)
    
    # 3. Stream sandbox output
    await websocket.send_json({
        "type": "tool_end",
        "tool": "execute_secure_python",
        "output": output
    })
    
    # Check if a chart was generated and stream it base64-encoded
    await check_and_stream_chart(websocket)
    
    await asyncio.sleep(0.5)
    
    # 4. Final summary response
    final_responses = [
        "Based on the sandbox execution outputs, the task is complete.",
        f"The data was successfully parsed and analyzed inside the secure sandbox environment."
    ]
    for r in final_responses:
        await websocket.send_json({"type": "response", "content": r + "\n"})
        await asyncio.sleep(0.3)


@app.websocket("/ws/chat")
async def websocket_chat_endpoint(websocket: WebSocket):
    """
    Handles websocket connections for real-time agent thought streaming
    and Docker sandbox tool outputs.
    """
    await websocket.accept()
    print("[WS] Client connected.")
    try:
        while True:
            # Wait for user input
            user_message = await websocket.receive_text()
            print(f"[WS] Received prompt: {user_message}")
            
            if HAS_REAL_KEYS:
                # Real LLM + LangGraph Streaming flow
                try:
                    inputs = {"messages": [HumanMessage(content=user_message)]}
                    async for event in agent_executor.astream_events(inputs, version="v2"):
                        kind = event["event"]
                        
                        if kind == "on_chat_model_stream":
                            chunk = event["data"]["chunk"]
                            if hasattr(chunk, "content") and chunk.content:
                                if not chunk.tool_call_chunks:
                                    await websocket.send_json({
                                        "type": "thought",
                                        "content": chunk.content
                                    })
                                    
                        elif kind == "on_tool_start":
                            tool_name = event["name"]
                            tool_input = event["data"].get("input", {})
                            code = tool_input.get("code", "")
                            await websocket.send_json({
                                "type": "tool_start",
                                "tool": tool_name,
                                "code": code
                            })
                            
                        elif kind == "on_tool_end":
                            tool_name = event["name"]
                            output = event["data"].get("output", "")
                            await websocket.send_json({
                                "type": "tool_end",
                                "tool": tool_name,
                                "output": str(output)
                            })
                            
                            # Check if tool execution produced output.png and stream it immediately
                            await check_and_stream_chart(websocket)
                            
                    # Final response done
                    await websocket.send_json({"type": "response", "content": "\nAgent execution finished."})
                    
                except Exception as e:
                    error_msg = f"Error in LLM flow: {e}. Falling back to simulation."
                    print(error_msg, file=sys.stderr)
                    await websocket.send_json({"type": "thought", "content": f"\nSystem note: {error_msg}\n"})
                    await run_simulated_agent(user_message, websocket)
            else:
                # Mock simulation flow executing real code in docker
                await run_simulated_agent(user_message, websocket)
                
    except WebSocketDisconnect:
        print("[WS] Client disconnected.")
    except Exception as e:
        print(f"[WS] Error: {e}", file=sys.stderr)


@app.get("/")
async def get_index():
    """
    Serves the static index.html dashboard.
    """
    return FileResponse("index.html")

# Serve any static files if needed
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
