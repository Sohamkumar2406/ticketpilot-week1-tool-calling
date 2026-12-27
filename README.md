# TicketPilot — Week 1: Your First Tool-Calling LLM Call

**SkillMe AI Engineer Internship · Week 1**

This project implements a manual end-to-end tool-calling (function calling) loop with the **Google Gemini API** (`google-genai` SDK). Instead of guessing an order status, the LLM inspects the available tool schemas, chooses the right Python function with extracted arguments, waits for local execution, and writes a final grounded answer from the tool's output.

## What Is a Tool Call?

A **tool call** allows an LLM to pause text generation and emit a structured request to invoke an external function you defined:

```
User Prompt ("What's the status of order A123?")
   │
   ▼
Gemini API (+ JSON tool schemas, automatic calling disabled)
   │  returns structured FunctionCall: lookup_order_status(order_id="A123")
   ▼
Your Python Code executes lookup_order_status("A123") locally
   │  returns dict: {"found": True, "status": "Shipped", ...}
   ▼
Send FunctionResponse back to Gemini API
   │
   ▼
Final Natural-Language Answer grounded in the real tool output
```

Because automatic function calling is explicitly disabled (`AutomaticFunctionCallingConfig(disable=True)`), the raw tool-call step is printed before the function executes—making it easy to inspect and debug.

## Project Structure

```
ticketpilot-week1-tool-calling/
├── main.py             # Manual tool-calling loop + mock order/customer tools
├── test_tools.py       # Offline unit tests (no API key required)
├── requirements.txt    # Python dependencies (google-genai, python-dotenv)
├── .env.example        # Safe template for your Gemini API key
├── .gitignore          # Ensures .env is never committed
└── README.md           # Project overview and run instructions
```

## Setup & How to Run

### 1. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure your free Gemini API key

1. Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
3. Open `.env` and replace `your_gemini_api_key_here` with your real key. (`.env` is already listed in `.gitignore` so it will never be committed.)

### 3. Run the demo script

```bash
python3 main.py
```

By default, `main.py` runs 3 scenarios:
1. **Known Order ID:** `"What's the status of order A123?"` → calls `lookup_order_status`, returns grounded shipping status.
2. **Unknown Order ID:** `"Can you check the shipping status of order Z999?"` → tool returns `"not found"`, and the model reports that honestly.
3. **Stretch Goal (Multi-Tool Chaining):** `"Can you look up priya.sharma@example.com and tell me the status of her latest order?"` → chains `lookup_customer` → `lookup_order_status`.

You can also pass a custom prompt:

```bash
python3 main.py --prompt "Where is order D101?"
```

### 4. Run offline unit tests (no API key needed)

```bash
python3 -m unittest test_tools.py -v
```

## Done-When Checklist

- [x] Asking about a known order ID returns a correct, tool-grounded answer, not a guess
- [x] Asking about an unknown order ID makes the tool return `'not found'` and the model reports that honestly
- [x] API key is stored in `.env` (gitignored) and never appears in committed code or Git history
- [x] Printing the raw API response shows a clear tool-call step before the final answer
- [x] **Stretch Goal:** Second tool `lookup_customer(email: str)` supports chaining both tools in one conversation
