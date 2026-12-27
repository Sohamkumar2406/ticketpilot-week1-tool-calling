"""
TicketPilot — Week 1: Your First Tool-Calling LLM Call
SkillMe AI Engineer Internship

Demonstrates manual tool/function calling with the Google Gemini API (`google-genai` SDK):
1. Sends a user query + tool JSON schemas to Gemini with automatic function calling disabled.
2. Prints the raw API response showing the model's structured tool-call step.
3. Executes the matching local Python function (`lookup_order_status` or `lookup_customer`).
4. Sends the tool result back as a `FunctionResponse` part.
5. Loops until the model returns a final, grounded natural-language answer.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Callable

from dotenv import load_dotenv
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# 1. Mock Data (5–6 fake orders + fake customers for the Stretch Goal)
# ---------------------------------------------------------------------------

ORDERS_DB: dict[str, dict[str, Any]] = {
    "A123": {
        "order_id": "A123",
        "customer_email": "priya.sharma@example.com",
        "item": "Wireless Mechanical Keyboard",
        "status": "Shipped",
        "carrier": "BlueDart",
        "tracking_number": "BD90482173IN",
        "eta": "2026-12-29",
    },
    "B456": {
        "order_id": "B456",
        "customer_email": "rahul.verma@example.com",
        "item": "USB-C Docking Station",
        "status": "Delivered",
        "carrier": "Delhivery",
        "tracking_number": "DL44219801IN",
        "delivered_on": "2026-12-24",
    },
    "C789": {
        "order_id": "C789",
        "customer_email": "ananya.rao@example.com",
        "item": "Noise-Cancelling Headphones",
        "status": "Processing",
        "carrier": "Pending Assignment",
        "tracking_number": None,
        "eta": "2027-01-02",
    },
    "D101": {
        "order_id": "D101",
        "customer_email": "vikram.patel@example.com",
        "item": "27-inch 4K Monitor",
        "status": "Out for Delivery",
        "carrier": "DTDC",
        "tracking_number": "DT77123409IN",
        "eta": "2026-12-27",
    },
    "E202": {
        "order_id": "E202",
        "customer_email": "priya.sharma@example.com",
        "item": "Ergonomic Laptop Stand",
        "status": "Cancelled",
        "carrier": None,
        "tracking_number": None,
        "note": "Cancelled by customer before dispatch; refund issued.",
    },
    "F303": {
        "order_id": "F303",
        "customer_email": "rahul.verma@example.com",
        "item": "Webcam 1080p Pro",
        "status": "Shipped",
        "carrier": "BlueDart",
        "tracking_number": "BD90881234IN",
        "eta": "2026-12-30",
    },
}

CUSTOMERS_DB: dict[str, dict[str, Any]] = {
    "priya.sharma@example.com": {
        "name": "Priya Sharma",
        "email": "priya.sharma@example.com",
        "tier": "Pro",
        "order_ids": ["A123", "E202"],
        "latest_order_id": "A123",
    },
    "rahul.verma@example.com": {
        "name": "Rahul Verma",
        "email": "rahul.verma@example.com",
        "tier": "Standard",
        "order_ids": ["B456", "F303"],
        "latest_order_id": "F303",
    },
    "ananya.rao@example.com": {
        "name": "Ananya Rao",
        "email": "ananya.rao@example.com",
        "tier": "Pro",
        "order_ids": ["C789"],
        "latest_order_id": "C789",
    },
    "vikram.patel@example.com": {
        "name": "Vikram Patel",
        "email": "vikram.patel@example.com",
        "tier": "Standard",
        "order_ids": ["D101"],
        "latest_order_id": "D101",
    },
}


# ---------------------------------------------------------------------------
# 2. Local Python Tool Functions
# ---------------------------------------------------------------------------

def lookup_order_status(order_id: str) -> dict[str, Any]:
    """Look up the current shipping status of an order by its ID."""
    normalized = order_id.strip().upper()
    order = ORDERS_DB.get(normalized)
    if order is None:
        return {
            "found": False,
            "order_id": normalized,
            "status": "not found",
            "message": f"No order found with ID '{normalized}'.",
        }
    return {"found": True, **order}


def lookup_customer(email: str) -> dict[str, Any]:
    """Look up a customer profile and their associated order IDs by email (Stretch Goal)."""
    normalized = email.strip().lower()
    customer = CUSTOMERS_DB.get(normalized)
    if customer is None:
        return {
            "found": False,
            "email": normalized,
            "status": "not found",
            "message": f"No customer found with email '{normalized}'.",
        }
    return {"found": True, **customer}


TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
}


# ---------------------------------------------------------------------------
# 3. Tool JSON Schemas (Gemini `FunctionDeclaration` format)
# ---------------------------------------------------------------------------

LOOKUP_ORDER_STATUS_DECLARATION = types.FunctionDeclaration(
    name="lookup_order_status",
    description=(
        "Look up the current shipping status, item, carrier, tracking number, and "
        "ETA of an order by its unique order ID (e.g., 'A123'). Returns 'not found' "
        "if the order ID does not exist."
    ),
    parameters={
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "The unique order identifier, such as 'A123' or 'B456'.",
            }
        },
        "required": ["order_id"],
    },
)

LOOKUP_CUSTOMER_DECLARATION = types.FunctionDeclaration(
    name="lookup_customer",
    description=(
        "Look up a customer profile, support tier, order IDs, and latest order ID "
        "using their email address. Use this before lookup_order_status when the "
        "user gives an email address instead of an order ID."
    ),
    parameters={
        "type": "object",
        "properties": {
            "email": {
                "type": "string",
                "description": "The customer's email address, e.g., 'priya.sharma@example.com'.",
            }
        },
        "required": ["email"],
    },
)

TOOLS = [
    types.Tool(
        function_declarations=[
            LOOKUP_ORDER_STATUS_DECLARATION,
            LOOKUP_CUSTOMER_DECLARATION,
        ]
    )
]

SYSTEM_INSTRUCTION = (
    "You are TicketPilot, a helpful customer support assistant. "
    "Always use the provided tools to verify customer and order information before answering. "
    "Never guess or invent order statuses. If a tool returns 'not found', state that honestly."
)


# ---------------------------------------------------------------------------
# 4. Manual Tool-Calling Agent Loop
# ---------------------------------------------------------------------------

def run_tool_calling_turn(
    client: genai.Client,
    model: str,
    user_message: str,
    max_steps: int = 5,
) -> str:
    """Run one user query through the full manual tool-calling loop."""
    print("\n" + "=" * 72)
    print(f"USER QUERY: {user_message}")
    print("=" * 72)

    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_message)],
        )
    ]

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=TOOLS,
        temperature=0.0,
        # Disable automatic function calling so we can inspect the raw tool-call step
        # and execute the Python function manually.
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    for step in range(1, max_steps + 1):
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )

        # Print the raw response summary for the step so the tool-call step is clearly visible
        function_calls = response.function_calls or []
        print(f"\n--- Step {step}: Raw Model Response ---")
        if function_calls:
            raw_calls = [
                {
                    "id": getattr(fc, "id", None),
                    "name": fc.name,
                    "args": dict(fc.args) if fc.args else {},
                }
                for fc in function_calls
            ]
            print(json.dumps({"type": "tool_call", "function_calls": raw_calls}, indent=2))
        else:
            final_text = response.text or ""
            print(json.dumps({"type": "final_text", "text": final_text}, indent=2))
            print("\nFINAL ANSWER:")
            print(final_text)
            return final_text

        # Append the model's candidate content (containing the function_call part(s))
        if response.candidates and response.candidates[0].content:
            contents.append(response.candidates[0].content)

        # Execute each requested tool locally and collect FunctionResponse parts
        tool_parts: list[types.Part] = []
        for fc in function_calls:
            func_name = fc.name
            func_args = dict(fc.args) if fc.args else {}
            func_id = getattr(fc, "id", None)

            fn = TOOL_REGISTRY.get(func_name)
            if fn is None:
                result: dict[str, Any] = {
                    "found": False,
                    "error": f"Unknown tool requested: {func_name}",
                }
            else:
                print(f"\n[Local Execution] {func_name}({json.dumps(func_args)})")
                try:
                    result = fn(**func_args)
                except Exception as exc:
                    result = {"found": False, "error": str(exc)}

            print(f"[Tool Result]     {json.dumps(result)}")

            response_kwargs: dict[str, Any] = {
                "name": func_name,
                "response": {"result": result},
            }
            if func_id is not None:
                response_kwargs["id"] = func_id

            tool_parts.append(types.Part.from_function_response(**response_kwargs))

        # Send tool result(s) back to the model
        contents.append(types.Content(role="tool", parts=tool_parts))

    raise RuntimeError(f"Exceeded max_steps={max_steps} without a final text response.")


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="TicketPilot Week 1 — Manual Tool-Calling Demo with Google Gemini API"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Optional single prompt to run instead of the 3 default demo queries.",
    )
    args = parser.parse_args()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print(
            "ERROR: GEMINI_API_KEY is not set.\n"
            "1. Copy .env.example to .env\n"
            "2. Get a free API key from https://aistudio.google.com/apikey\n"
            "3. Paste it into .env as GEMINI_API_KEY=your_key_here",
            file=sys.stderr,
        )
        sys.exit(1)

    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    client = genai.Client(api_key=api_key)

    if args.prompt:
        prompts = [args.prompt]
    else:
        prompts = [
            # 1. Known order ID (Required)
            "What's the status of order A123?",
            # 2. Unknown order ID (Required)
            "Can you check the shipping status of order Z999?",
            # 3. Two-part chained tool call (Stretch Goal)
            "Can you look up priya.sharma@example.com and tell me the status of her latest order?",
        ]

    for prompt in prompts:
        run_tool_calling_turn(client, model, prompt)


if __name__ == "__main__":
    main()
