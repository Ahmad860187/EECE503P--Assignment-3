# Clean Break: a customer chat agent with routing, tools and self-review

Noor is a website chat assistant for Clean Break, a small Beirut business concept that handles the practical side of a
breakup (moving out, swapping belongings, storage). It answers from the business documents only, records
leads and unanswered questions through tool calls, and reviews its own draft before replying.

This is the first of three Clean Break projects. The next two are a [ReAct agent](https://github.com/Ahmad860187/clean-break-react-agent) and an [MCP server](https://github.com/Ahmad860187/clean-break-mcp-server).

## How it works

```mermaid
flowchart LR
    M[Customer message] --> R{Router}
    R -->|regex rules first,<br>then an LLM call| I[general / lead / feedback]
    I --> A[Agent loop<br>up to 4 steps]
    A -->|tool calls| T[record_customer_interest<br>record_feedback]
    T --> L[(logs/*.jsonl)]
    A --> D[Draft reply]
    D --> F[Reflection check]
    F --> O[Reply shown in Gradio]
```

- The system prompt is the persona, the rules, a note for the routed intent and the full text of
  `me/about_business.pdf` plus `me/business_summary.txt`. Noor is told to quote prices as written and to log
  anything the documents don't cover instead of guessing.
- The router (`route_message`) tries cheap regex rules first. They catch complaints, email addresses and booking words, and only
  messages they don't match go to a small Gemini model, which returns `general`, `lead` or `feedback`.
- `record_customer_interest` validates the email and appends to `logs/leads.jsonl`;
  `record_feedback` appends to `logs/feedback.jsonl`. Both are defined with MCP-style input and output
  schemas and converted to OpenAI function-calling format. For feedback, and for a lead that includes an
  email, the first model call is forced to use the matching tool (`tool_choice`).
- In `reflect`, a second model checks the draft against five rules: facts come from the
  documents, nothing is claimed as "passed on" unless a tool ran, a lead without an email is asked for one,
  replies stay short and neutral, and safety messages point to 112. It returns the draft or a corrected
  version, and every review is logged to `logs/reflection.jsonl`.
- `ask_gemini` handles model fallback. Calls go through Gemini's OpenAI-compatible endpoint. If a model returns
  404 or 429 or times out, the next model in the list is tried, and models that hit their daily quota are
  skipped for the rest of the session.

`business_agent.ipynb` builds the same agent step by step and keeps its outputs: a router check on sample
messages, a full test conversation and the resulting logs. `app.py` is the same code as a script.

## Running it

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # then put your Gemini key in .env
python app.py
```

A free Google AI Studio key is enough. `GEMINI_MODEL` in `.env` changes the main model. Logs are written to
`logs/` (git-ignored).

## Tech stack

Python, OpenAI SDK against the Gemini API, Gradio, pypdf.
