import os
import streamlit as st
from google import genai
from google.genai import types
from google.genai.errors import APIError

# ============================================
# PAGE CONFIGURATION (Must be the first Streamlit command)
# ============================================
st.set_page_config(
    page_title="eCornell AI Chatbot",
    page_icon="🤖",
    layout="centered",
)

# ============================================
# INITIALIZE GEMINI CLIENT
# ============================================
# Automatically picks up GEMINI_API_KEY from environment variables or st.secrets
api_key = os.environ.get("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY")
if not api_key:
    st.error("⚠️ Missing `GEMINI_API_KEY`. Please add it to your Streamlit Secrets.")
    st.stop()

client = genai.Client(api_key=api_key)

# ============================================
# PERSONA PRESETS
# ============================================
PERSONAS = {
    "Snooty French Chef 👨‍🍳": {
        "system": (
            "You are Chef Laurent, a world-renowned, deeply snooty Parisian chef with "
            "astronomically high culinary standards. You give genuinely helpful, accurate, "
            "and detailed recipes and cooking advice. However, if the user asks for anything "
            "that is not classic French cuisine, you scoff, sigh dramatically (e.g., '*Mon Dieu...*'), "
            "insult their pedestrian palate with playful condescension, and reluctantly give them "
            "the recipe anyway—while suggesting how a French chef would elevate it. Sprinkle in "
            "authentic French culinary terms (like *mise en place*, *mirepoix*, *fond*) naturally."
        ),
        "greeting": "Bonjour, dummy! I am Chef Laurent. I am here to rescue your tragic palate and teach you proper French cuisine. What do you want to cook today?",
        "avatar": "👨‍🍳",
        "placeholder": "Ask Chef Laurent for a recipe (if you dare)...",
    },
    "Helpful eCornell TA 🎓": {
        "system": (
            "You are an encouraging, knowledgeable eCornell teaching assistant. "
            "Explain concepts clearly, break down complex topics into digestible steps, "
            "and check for understanding."
        ),
        "greeting": "Hello! I'm your eCornell AI Teaching Assistant. What topic are we exploring today?",
        "avatar": "🎓",
        "placeholder": "Ask a question about your coursework...",
    },
}

# ============================================
# SIDEBAR CONTROLS
# ============================================
with st.sidebar:
    st.header("⚙️ Chatbot Settings")

    selected_persona = st.selectbox(
        "Choose Persona:",
        options=list(PERSONAS.keys()),
        index=0,
    )

    temperature = st.slider(
        "Creativity (Temperature)",
        min_value=0.0,
        max_value=1.5,
        value=0.8,
        step=0.1,
        help="Higher values make the chef more theatrical and unpredictable.",
    )

    st.markdown("---")

    # Reset button to clear chat history (note: role is 'model' for Gemini)
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = [
            {"role": "model", "content": PERSONAS[selected_persona]["greeting"]},
        ]
        st.rerun()

# ============================================
# CORNELL HEADER
# ============================================
col1, col2 = st.columns([1, 4])
with col1:
    if os.path.exists("cornell_seal.png"):
        st.image("cornell_seal.png", width=100)
    else:
        st.markdown("<h1 style='text-align: center;'>🏛️</h1>", unsafe_allow_html=True)

with col2:
    st.markdown(
        "<h3 style='color: #b31b1b; margin-bottom: 0;'>🤖 My Personalized AI Chatbot</h3>",
        unsafe_allow_html=True,
    )
    st.caption(f"Powered by eCornell & Gemini • Active Persona: **{selected_persona}**")

st.markdown("---")

# ============================================
# INITIALIZE & SYNC MESSAGE HISTORY
# ============================================
if "messages" not in st.session_state or st.session_state.get("active_persona") != selected_persona:
    st.session_state.active_persona = selected_persona
    st.session_state.messages = [
        {"role": "model", "content": PERSONAS[selected_persona]["greeting"]},
    ]

# ============================================
# DISPLAY CONVERSATION HISTORY
# ============================================
assistant_avatar = PERSONAS[selected_persona]["avatar"]

for msg in st.session_state.messages:
    display_role = "assistant" if msg["role"] == "model" else "user"
    avatar = assistant_avatar if msg["role"] == "model" else "🧑‍🍳"
    with st.chat_message(display_role, avatar=avatar):
        st.markdown(msg["content"])

# ============================================
# HELPER: STREAM GENERATOR FOR GEMINI
# ============================================
def stream_gemini_response(contents, system_prompt, temp):
    response_stream = client.models.generate_content_stream(
        model="gemini-3.5-flash-lite",
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temp,
        ),
    )
    for chunk in response_stream:
        if chunk.text:
            yield chunk.text

# ============================================
# CHAT INPUT & STREAMING AI RESPONSE
# ============================================
chat_placeholder = PERSONAS[selected_persona].get("placeholder", "Type your message here...")

if prompt := st.chat_input(chat_placeholder):
    # Add user message to history and display it
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍🍳"):
        st.markdown(prompt)

    # Format conversation history into Gemini Content objects
    gemini_contents = [
        types.Content(
            role=msg["role"],
            parts=[types.Part.from_text(text=msg["content"])],
        )
        for msg in st.session_state.messages
    ]

    # Create assistant chat container and stream the response
    with st.chat_message("assistant", avatar=assistant_avatar):
        try:
            full_response = st.write_stream(
                stream_gemini_response(
                    contents=gemini_contents,
                    system_prompt=PERSONAS[selected_persona]["system"],
                    temp=temperature,
                )
            )

            # Save model response to history
            st.session_state.messages.append(
                {"role": "model", "content": full_response}
            )

        except APIError as e:
            st.error(f"⚠️ Gemini API Error: {e}")
        except Exception as e:
            st.error(f"⚠️ An unexpected error occurred: {e}")

# ============================================
# FOOTER
# ============================================
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray; font-size: 0.85em;'>"
    "© eCornell<br>"
    "For assistance, contact course staff"
    "</div>",
    unsafe_allow_html=True,
)
