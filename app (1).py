import os, json
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash"   # if Google retires it, change to the newest Flash model name

# ---------- 1. API key (Streamlit Cloud secrets, or Colab environment) ----------
try:
    API_KEY = st.secrets["GEMINI_API_KEY"]
except Exception:
    API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    st.error("GEMINI_API_KEY not found. Add it in Secrets (Streamlit) or os.environ (Colab).")
    st.stop()

client = genai.Client(api_key=API_KEY)
df = pd.read_csv("products.csv")

# ---------- 2. Tool 1: understand the customer ----------
def extract_profile(history):
    chat = "\n".join(f"{m['role']}: {m['content']}" for m in history)
    prompt = f"""Read this skincare chat. Return ONLY JSON like:
{{"skin_type": "oily|dry|combination|sensitive|normal|unknown",
  "concerns": [any of: acne, pigmentation, dark_spots, dullness, dryness, oiliness, aging, sensitivity, pores],
  "budget": total budget in INR as a number, or 0 if the customer has not said}}

Chat:
{chat}"""
    r = client.models.generate_content(
        model=MODEL, contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"))
    return json.loads(r.text)

# ---------- 3. Tool 2: pick real products from our list within budget ----------
SHARE = {"cleanser": 0.20, "serum": 0.30, "moisturizer": 0.25, "sunscreen": 0.25}

def pick_products(profile):
    skin, concerns, budget = profile["skin_type"], profile["concerns"], profile["budget"]
    picks = []
    for cat, share in SHARE.items():
        d = df[(df.category == cat) & df.skin_type.str.contains(skin)].copy()
        if d.empty:
            continue
        d["score"] = d.concerns.apply(lambda c: len(set(c.split(";")) & set(concerns)))
        d = d.sort_values(["score", "price_inr"], ascending=[False, True])
        fit = d[d.price_inr <= budget * share]
        row = fit.iloc[0] if not fit.empty else d.sort_values("price_inr").iloc[0]
        picks.append(row.to_dict())
    return picks

# ---------- 4. Agent brain ----------
RULES = """You are a friendly skincare advisor for an Indian brand's website.
Rules: use ONLY the products given to you, never invent products or prices.
Give a short Morning routine and Night routine with simple steps.
Mention each product's price in Rs and the total. Add a patch-test tip.
For severe acne, pain, infection or sudden rashes, tell them to see a dermatologist.
Keep it simple, warm and short. You are not a doctor."""

def ask_llm(history, extra):
    chat = "\n".join(f"{m['role']}: {m['content']}" for m in history)
    r = client.models.generate_content(
        model=MODEL, contents=f"{extra}\n\nChat so far:\n{chat}",
        config=types.GenerateContentConfig(system_instruction=RULES))
    return r.text

def agent_reply(history):
    profile = extract_profile(history)
    missing = []
    if profile["skin_type"] == "unknown": missing.append("skin type")
    if not profile["concerns"]:           missing.append("skin problems")
    if not profile["budget"]:             missing.append("budget in Rs")
    if missing:
        return ask_llm(history, f"Reply to the customer and politely ask ONLY for: {', '.join(missing)}. One short message.")
    picks = pick_products(profile)
       total = sum(p["price_inr"] for p in picks)
    note = ""
    if total > profile["budget"]:
        note = "The total is over the customer's budget. Say so honestly and suggest which step to buy later."
    return ask_llm(history,
        f"Customer profile: {profile}\nProducts to recommend: {json.dumps(picks)}\nTotal: Rs {total}\n{note}\n"
        "Write the final reply with morning and night routine.")

# ---------- 5. Chat screen ----------
st.set_page_config(page_title="Skincare Advisor", page_icon="🧴")
st.title("🧴 AI Skincare Advisor")
st.caption("Tell me your skin type, problems and budget. Prices are sample prices.")

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant",
        "content": "Hi! 👋 I'm your skincare advisor. What's your skin type and what skin problems do you have?"}]

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])

if text := st.chat_input("Type here..."):
    st.session_state.messages.append({"role": "user", "content": text})
    with st.chat_message("user"):
        st.write(text)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            reply = agent_reply(st.session_state.messages)
        st.write(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
