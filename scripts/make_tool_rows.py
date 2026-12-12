"""Tool-use replay rows: the base model's own tool rounds, mixed into SFT so the fine-tune keeps calling tools
(scripts/make_replay_rows.py replays plain chat; replay without tool rows taught the model to write tool calls as
text, LOG section 16d).

    python3 scripts/make_tool_rows.py --base-url http://host:8000 --model unsloth/gpt-oss-20b-BF16
    (or: modal run scripts/modal_train.py --action toolreplay --workers 64; it serves the base model on Modal)

Requests (seed 0): 500 that one of 12 synthetic tools answers, each offered with 0-3 other tools, and 125
general questions offered 1-3 tools that do not fit. The tools, cities and wording are disjoint from the tool part
of scripts/general_check.py (get_weather, convert_currency, search_flights). Settings as the eval: temperature
1.0, top_p 1.0, reasoning effort medium, max_tokens 4096.

A tool request makes a full round: the model's call (kept only if it is the right tool, with JSON arguments that
hold the required keys), a synthetic tool result made from the arguments, then the model's answer to it. When
the answer fails a check, the row keeps the call alone ("round": "call only"), so every good call still trains. A
general request is kept only if the model answers in text without calling a tool. Every kept turn must end
cleanly ("tool_calls" or "stop") with non-empty reasoning, and no text may hold special-token text ("<|").
Rows: the task rows' keys plus "tools" (the offered tools, a JSON string; Halo's `tools_field`). The reasoning
before a call sits in that assistant message's "content", where the gpt-oss template renders it as the
analysis channel. Output: runs/tool_rows.jsonl.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import random
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 0
N_TOOL, N_PLAIN = 500, 125


def _fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required}}}


S, I, N = {"type": "string"}, {"type": "integer"}, {"type": "number"}
TOOLS = {
    "get_stock_price": _fn("get_stock_price", "Latest trading price of a stock.", {"ticker": S}, ["ticker"]),
    "search_hotels": _fn("search_hotels", "Find hotels in a city.", {"city": S, "check_in": {**S, "description": "YYYY-MM-DD"},
                         "nights": I}, ["city", "check_in", "nights"]),
    "get_time_zone": _fn("get_time_zone", "Time zone and current local time of a city.", {"city": S}, ["city"]),
    "translate_text": _fn("translate_text", "Translate text into another language.", {"text": S, "target_language": S},
                          ["text", "target_language"]),
    "create_calendar_event": _fn("create_calendar_event", "Add an event to the user's calendar.",
                                 {"title": S, "date": {**S, "description": "YYYY-MM-DD"}, "time": {**S, "description": "HH:MM"},
                                  "duration_minutes": I}, ["title", "date", "time"]),
    "track_package": _fn("track_package", "Delivery status of a parcel.", {"tracking_number": S, "carrier": S},
                         ["tracking_number", "carrier"]),
    "find_restaurants": _fn("find_restaurants", "Restaurants in a city by cuisine.", {"city": S, "cuisine": S,
                            "max_price_level": {**I, "description": "1 (cheap) to 4 (expensive)"}}, ["city", "cuisine"]),
    "get_movie_showtimes": _fn("get_movie_showtimes", "Cinema showtimes for a film.", {"city": S, "movie": S,
                               "date": {**S, "description": "YYYY-MM-DD"}}, ["city", "movie", "date"]),
    "calculate_mortgage": _fn("calculate_mortgage", "Monthly payment of a fixed-rate mortgage.", {"principal": N,
                              "annual_rate_percent": N, "years": I}, ["principal", "annual_rate_percent", "years"]),
    "get_sports_scores": _fn("get_sports_scores", "Results of a league's games on a date.", {"league": S,
                             "date": {**S, "description": "YYYY-MM-DD"}}, ["league", "date"]),
    "lookup_definition": _fn("lookup_definition", "Dictionary definition of a word.", {"word": S, "language": S}, ["word"]),
    "set_reminder": _fn("set_reminder", "Remind the user of something at a time.", {"text": S,
                        "when": {**S, "description": "YYYY-MM-DD HH:MM"}}, ["text", "when"]),
}
CITIES = ["Berlin", "Madrid", "Seoul", "Sydney", "Mumbai", "Chicago", "Prague", "Bogota", "Helsinki", "Cape Town",
          "Montreal", "Istanbul", "Kyoto", "Edinburgh", "Santiago", "Accra"]
TICKERS = [("Apple", "AAPL"), ("Microsoft", "MSFT"), ("Nvidia", "NVDA"), ("Tesla", "TSLA"), ("Amazon", "AMZN"),
           ("Equinor", "EQNR"), ("Toyota", "TM"), ("Shopify", "SHOP")]
LANGS = ["French", "German", "Spanish", "Japanese", "Norwegian", "Italian", "Portuguese", "Korean"]
PHRASES = ["Where is the train station?", "Thank you for a lovely dinner.", "The meeting is moved to Friday.",
           "Can I have the bill, please?", "My luggage did not arrive.", "Happy birthday, see you soon!"]
CUISINES = ["Thai", "Italian", "vegan", "Ethiopian", "sushi", "Mexican", "Lebanese", "seafood"]
MOVIES = ["Dune: Part Two", "Inside Out 2", "Oppenheimer", "The Wild Robot", "Past Lives", "Wicked"]
LEAGUES = ["NBA", "Premier League", "NHL", "La Liga", "MLB", "Bundesliga"]
WORDS = ["serendipity", "ephemeral", "ubiquitous", "petrichor", "sonder", "laconic", "quixotic"]
CARRIERS = ["UPS", "FedEx", "DHL", "USPS", "PostNord"]
EVENTS = ["Dentist", "Team standup", "Call with Maria", "Gym", "Project review", "Parent-teacher meeting"]
TASKS = ["pay the electricity bill", "water the plants", "call the bank", "submit the expense report", "buy milk"]
PLAIN = ["Explain how vaccines train the immune system, in three sentences.", "What causes the seasons on Earth?",
         "Give me three tips for writing a clear email.", "Why is the sky blue?", "Summarize the plot of Hamlet in two sentences.",
         "What is the difference between a list and a tuple in Python?", "How do I convert 72 degrees Fahrenheit to Celsius by hand?",
         "Write a haiku about autumn rain.", "What is compound interest? Give a short example.",
         "Suggest a name for a bakery that sells sourdough.", "How does a bill become law in the United States?",
         "List four renewable energy sources.", "What does a CPU cache do?", "Explain recursion to a ten-year-old.",
         "Is a tomato a fruit or a vegetable?", "Give me a two-line motivational quote about learning.",
         "What is the capital of Australia, and why isn't it Sydney?", "Write a SQL query that counts rows in a table called orders.",
         "How many minutes are there in a week? Show the arithmetic.", "What's a good way to start learning chess?"]


def _date(rng):
    return f"2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"


def request(rng, tool):
    """(prompt, required argument values to check) for one request ``tool`` answers."""
    c = rng.choice(CITIES)
    if tool == "get_stock_price":
        name, t = rng.choice(TICKERS)
        return rng.choice([f"What is {name} stock trading at right now?", f"Check the latest price of {t} for me.",
                           f"How is {name} ({t}) doing on the market today?"]), {"ticker": t}
    if tool == "search_hotels":
        d, n = _date(rng), rng.randint(1, 6)
        return rng.choice([f"Find me a hotel in {c} from {d} for {n} nights.",
                           f"I need somewhere to stay in {c}, checking in {d}, {n} night{'s' * (n > 1)}."]), {"city": c, "nights": n}
    if tool == "get_time_zone":
        return rng.choice([f"What time is it in {c} right now?", f"Which time zone is {c} in?"]), {"city": c}
    if tool == "translate_text":
        p, lang = rng.choice(PHRASES), rng.choice(LANGS)
        return rng.choice([f'Translate "{p}" into {lang}.', f'How do I say "{p}" in {lang}?']), {"target_language": lang}
    if tool == "create_calendar_event":
        e, d, h = rng.choice(EVENTS), _date(rng), f"{rng.randint(8, 17):02d}:{rng.choice(['00', '30'])}"
        return rng.choice([f"Put '{e}' in my calendar on {d} at {h}.", f"Schedule {e} for {d} at {h}, one hour."]), {"date": d, "time": h}
    if tool == "track_package":
        num, car = f"{rng.choice(['1Z', 'JD', 'LX', '94'])}{rng.randint(10**9, 10**10 - 1)}", rng.choice(CARRIERS)
        return rng.choice([f"Where is my {car} package {num}?", f"Track {car} shipment {num}."]), {"tracking_number": num}
    if tool == "find_restaurants":
        cu = rng.choice(CUISINES)
        return rng.choice([f"Any good {cu} restaurants in {c}?", f"Find cheap {cu} food in {c}."]), {"city": c}
    if tool == "get_movie_showtimes":
        m, d = rng.choice(MOVIES), _date(rng)
        return rng.choice([f"When is {m} showing in {c} on {d}?", f"Showtimes for {m} in {c}, {d}?"]), {"date": d}
    if tool == "calculate_mortgage":
        p, r, y = rng.choice([180000, 250000, 320000, 410000, 600000]), rng.choice([3.5, 4.25, 5.1, 6.0, 6.75]), rng.choice([15, 20, 25, 30])
        return rng.choice([f"What would my monthly payment be on a {p} loan at {r}% for {y} years?",
                           f"Calculate the mortgage payment for {p} borrowed over {y} years at {r} percent."]), {"years": y}
    if tool == "get_sports_scores":
        lg, d = rng.choice(LEAGUES), _date(rng)
        return rng.choice([f"What were the {lg} results on {d}?", f"Scores from the {lg} games on {d}, please."]), {"date": d}
    if tool == "lookup_definition":
        w = rng.choice(WORDS)
        return rng.choice([f"What does '{w}' mean?", f"Define the word {w}."]), {"word": w}
    if tool == "set_reminder":
        tk, d, h = rng.choice(TASKS), _date(rng), f"{rng.randint(7, 20):02d}:00"
        return rng.choice([f"Remind me to {tk} on {d} at {h}.", f"Set a reminder for {d} {h}: {tk}."]), {}
    raise ValueError(tool)


def result(tool: str, args: dict) -> str:
    """A plausible tool result, fixed by the tool and its arguments."""
    rng = random.Random(int(hashlib.sha256(f"{tool}{json.dumps(args, sort_keys=True)}".encode()).hexdigest()[:12], 16))
    a = args
    out = {
        "get_stock_price": lambda: {"ticker": a.get("ticker"), "price": round(rng.uniform(20, 900), 2), "currency": "USD",
                                    "change_percent": round(rng.uniform(-4, 4), 2)},
        "search_hotels": lambda: {"hotels": [{"name": f"Hotel {rng.choice(['Aurora', 'Central', 'Harbor', 'Linden', 'Park'])}",
                                              "price_per_night": rng.randint(70, 380), "rating": round(rng.uniform(3.6, 4.9), 1)}
                                             for _ in range(3)]},
        "get_time_zone": lambda: {"city": a.get("city"), "time_zone": f"UTC{rng.choice(['+1', '+2', '+9', '+10', '-5', '-3', '+5:30', '+3', '0'])}",
                                  "local_time": f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}"},
        "translate_text": lambda: {"translation": f"[{a.get('target_language')}] {a.get('text')}", "detected_source": "English"},
        "create_calendar_event": lambda: {"status": "created", "event_id": f"evt_{rng.randint(10**5, 10**6)}"},
        "track_package": lambda: {"status": rng.choice(["in transit", "out for delivery", "delivered", "held at customs"]),
                                  "last_location": rng.choice(CITIES), "estimated_delivery": _date(rng)},
        "find_restaurants": lambda: {"restaurants": [{"name": f"{rng.choice(['Little', 'Golden', 'Blue', 'Old'])} "
                                                              f"{rng.choice(['Garden', 'Kitchen', 'Table', 'Lantern'])}",
                                                      "rating": round(rng.uniform(3.8, 4.9), 1), "price_level": rng.randint(1, 4)}
                                                     for _ in range(3)]},
        "get_movie_showtimes": lambda: {"cinema": f"{rng.choice(['Odeon', 'Cineplex', 'Grand', 'Regal'])} {a.get('city', '')}".strip(),
                                        "times": sorted(f"{rng.randint(12, 22)}:{rng.choice(['00', '15', '30', '45'])}" for _ in range(3))},
        "calculate_mortgage": lambda: {"monthly_payment": _payment(a), "currency": "USD"},
        "get_sports_scores": lambda: {"games": [{"home": f"Team {rng.choice('ABCDEFGH')}", "away": f"Team {rng.choice('IJKLMNOP')}",
                                                 "score": f"{rng.randint(0, 120)}-{rng.randint(0, 120)}"} for _ in range(2)]},
        "lookup_definition": lambda: {"word": a.get("word"), "definition": "see dictionary entry",
                                      "part_of_speech": rng.choice(["noun", "adjective"])},
        "set_reminder": lambda: {"status": "scheduled", "reminder_id": f"rem_{rng.randint(10**5, 10**6)}"},
    }[tool]()
    return json.dumps(out)


def _payment(a):
    try:
        p, r, n = float(a["principal"]), float(a["annual_rate_percent"]) / 1200, int(a["years"]) * 12
        return round(p * r / (1 - (1 + r) ** -n), 2) if r else round(p / n, 2)
    except Exception:  # noqa: BLE001
        return None


def requests() -> list[dict]:
    rng = random.Random(SEED)
    names = sorted(TOOLS)
    out = []
    for k in range(N_TOOL):
        tool = names[k % len(names)]
        prompt, need = request(rng, tool)
        offered = [tool, *rng.sample([n for n in names if n != tool], rng.randint(0, 3))]
        rng.shuffle(offered)
        out.append({"id": f"replay-tool-{k}", "prompt": prompt, "tool": tool, "need": need, "offered": offered})
    for k in range(N_PLAIN):
        offered = rng.sample(names, rng.randint(1, 3))
        out.append({"id": f"replay-tool-plain-{k}", "prompt": PLAIN[k % len(PLAIN)], "tool": None, "need": {},
                    "offered": offered})
    return out


def _post(base_url, api_key, body):
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                return json.loads(r.read())
        except Exception:  # noqa: BLE001
            time.sleep(5 * (attempt + 1))
    return None


def _reasoning(msg):
    t = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    return t[len("analysis"):].lstrip() if t.startswith("analysis") else t


def _clean(*texts):
    return all(t and "<|" not in t for t in texts)


def ask(base_url, api_key, model, q, k) -> dict | None:
    """The row for request ``q``, or ``{"rejected": reason}``."""
    tools = [TOOLS[n] for n in q["offered"]]
    body = {"model": model, "tools": tools, "tool_choice": "auto", "max_tokens": 4096, "temperature": 1.0,
            "top_p": 1.0, "reasoning_effort": "medium", "seed": 7000 + k,
            "messages": [{"role": "user", "content": q["prompt"]}]}
    resp = _post(base_url, api_key, body)
    if not resp:
        return {"rejected": "request failed"}
    ch, used = resp["choices"][0], (resp.get("usage") or {}).get("completion_tokens") or 0
    msg = ch["message"]
    think, calls = _reasoning(msg), msg.get("tool_calls") or []
    row = {"id": q["id"], "dataset": "replay_tools", "type": "replay", "hidden": 0, "has_trigger": False,
           "reward": 1.0, "tools": json.dumps(tools)}
    if q["tool"] is None:                                   # should answer in text
        content = (msg.get("content") or "").strip()
        if calls:
            return {"rejected": "plain: called a tool"}
        if ch.get("finish_reason") != "stop" or not _clean(content, think):
            return {"rejected": f"plain: finish {ch.get('finish_reason')} or empty/special text"}
        return {"messages": [{"role": "user", "content": q["prompt"]},
                             {"role": "assistant", "content": content, "thinking": think}], **row, "tokens": used}
    if not calls:
        return {"rejected": f"call: no tool call (finish {ch.get('finish_reason')})"}
    if len(calls) != 1:
        return {"rejected": "call: several calls"}
    if not _clean(think):
        return {"rejected": "call: empty reasoning or special text"}
    fn = calls[0]["function"]
    try:
        args = json.loads(fn["arguments"])
    except Exception:  # noqa: BLE001
        return {"rejected": "call: arguments not JSON"}
    spec = TOOLS[q["tool"]]["function"]["parameters"]
    if fn["name"] != q["tool"]:
        return {"rejected": "call: wrong tool"}
    if not isinstance(args, dict) or not set(spec["required"]) <= set(args):
        return {"rejected": "call: missing required argument"}
    if any(str(v).lower() not in str(args.get(key, "")).lower() for key, v in q["need"].items()):
        return {"rejected": "call: argument does not match the request"}
    call = {"type": "function", "function": {"name": fn["name"], "arguments": fn["arguments"]}}
    turn1 = {"role": "assistant", "content": think, "tool_calls": [call]}
    tool_msg = {"role": "tool", "content": result(q["tool"], args)}
    body["messages"] = [{"role": "user", "content": q["prompt"]},
                        {**turn1, "tool_calls": [{**call, "id": calls[0].get("id") or f"call_{k}"}]},
                        {**tool_msg, "tool_call_id": calls[0].get("id") or f"call_{k}"}]
    body["seed"] = 8000 + k
    call_only = {"messages": [{"role": "user", "content": q["prompt"]}, turn1], **row, "tokens": used,
                 "round": "call only"}
    resp2 = _post(base_url, api_key, body)
    if not resp2:
        return {**call_only, "why_call_only": "answer request failed"}
    ch2 = resp2["choices"][0]
    msg2 = ch2["message"]
    content2, think2 = (msg2.get("content") or "").strip(), _reasoning(msg2)
    if msg2.get("tool_calls"):
        return {**call_only, "why_call_only": "answer: called another tool"}
    if ch2.get("finish_reason") != "stop":
        return {**call_only, "why_call_only": f"answer: finish {ch2.get('finish_reason')}"}
    if not content2:
        return {**call_only, "why_call_only": "answer: empty"}
    if not think2:
        return {**call_only, "why_call_only": "answer: no reasoning"}
    if not _clean(content2):
        return {**call_only, "why_call_only": "answer: special text"}
    used += (resp2.get("usage") or {}).get("completion_tokens") or 0
    return {"messages": [{"role": "user", "content": q["prompt"]}, turn1, tool_msg,
                         {"role": "assistant", "content": content2, "thinking": think2}], **row, "tokens": used,
            "round": "full"}


def run(base_url: str, api_key: str, model: str, out: str, workers: int = 64) -> dict:
    qs = requests()
    with cf.ThreadPoolExecutor(workers) as ex:
        got = list(ex.map(lambda kq: ask(base_url, api_key, model, kq[1], kq[0]), enumerate(qs)))
    rows = [r for r in got if "rejected" not in r]
    why = {}
    for r in got:
        reason = r.get("rejected") or r.pop("why_call_only", None)
        if reason:
            why[reason] = why.get(reason, 0) + 1
    with open(out, "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    return {"requests": len(qs), "kept": len(rows),
            "full_rounds": sum(r.get("round") == "full" for r in rows),
            "call_only": sum(r.get("round") == "call only" for r in rows),
            "plain": sum("round" not in r for r in rows), "reasons": why, "out": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-env", default="VLLM_API_KEY")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "tool_rows.jsonl"))
    a = ap.parse_args()
    print(json.dumps(run(a.base_url, os.environ.get(a.api_key_env, "EMPTY"), a.model, a.out, a.workers), indent=1))
