import os
import streamlit as st
from google import genai
from google.genai import types
from google.genai.errors import APIError

# ============================================
# PAGE CONFIGURATION (Must be the first Streamlit command)
# ============================================
st.set_page_config(
    page_title="My Personalized AI Chatbot",
    page_icon="🤖",
    layout="centered",
)

# ============================================
# INITIALIZE GEMINI CLIENT
# ============================================
api_key = os.environ.get("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY")
if not api_key:
    st.error("⚠️ Missing `GEMINI_API_KEY`. Please add it to your Streamlit Secrets.")
    st.stop()

client = genai.Client(api_key=api_key)

MODEL_ID = "gemini-3.5-flash-lite"
MAX_RECENT_MESSAGES = 8  # Number of recent messages to keep verbatim before compacting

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
    "Helpful Study Tutor 🎓": {
        "system": (
            "You are an encouraging, knowledgeable teaching assistant and study tutor. "
            "Explain concepts clearly, break down complex topics into digestible steps, "
            "and check for understanding."
        ),
        "greeting": "Hello! I'm your AI Study Tutor. What topic are we exploring today?",
        "avatar": "🎓",
        "placeholder": "Ask a question about any topic...",
    },
}

# ============================================
# HELPER: CONVERSATION SUMMARIZER
# ============================================
def generate_summary(messages_to_summarize, existing_summary=""):
    """Condenses a list of chat messages into a concise bulleted summary."""
    transcript = "\n".join(
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
        for m in messages_to_summarize
    )

    prompt = (
        "Summarize the following conversation concisely using bullet points. "
        "Preserve key facts, recipes, topics discussed, user preferences, and decisions made.\n\n"
    )
    if existing_summary:
        prompt += f"Previous Summary:\n{existing_summary}\n\n"
    prompt += f"New Conversation Turns:\n{transcript}\n\nUpdated Summary:"

    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.3),
    )
    return response.text.strip()

# ============================================
# INITIALIZE & SYNC SESSION STATE
# ============================================
# Initialize defaults before sidebar renders so sidebar buttons can interact with them
if "active_persona" not in st.session_state:
    st.session_state.active_persona = list(PERSONAS.keys())[0]

def reset_chat_state(persona_name):
    st.session_state.active_persona = persona_name
    st.session_state.messages = [
        {"role": "model", "content": PERSONAS[persona_name]["greeting"]},
    ]
    st.session_state.running_summary = ""
    st.session_state.summarized_count = 0
    st.session_state.user_recap = ""

if "messages" not in st.session_state:
    reset_chat_state(st.session_state.active_persona)

# ============================================
# SIDEBAR CONTROLS
# ============================================
with st.sidebar:
    st.header("⚙️ Chatbot Settings")

    selected_persona = st.selectbox(
        "Choose Persona:",
        options=list(PERSONAS.keys()),
        index=list(PERSONAS.keys()).index(st.session_state.active_persona),
    )

    # Reset history if persona changed
    if selected_persona != st.session_state.active_persona:
        reset_chat_state(selected_persona)
        st.rerun()

    temperature = st.slider(
        "Creativity (Temperature)",
        min_value=0.0,
        max_value=1.5,
        value=0.8,
        step=0.1,
        help="Higher values make the assistant more theatrical and unpredictable.",
    )

    st.markdown("---")
    st.subheader("📝 Conversation Summary")

    # On-demand summary button for the user
    if st.button("✨ Summarize Chat Now", use_container_width=True):
        if len(st.session_state.messages) <= 1:
            st.info("Send a few messages first to generate a summary!")
        else:
            with st.spinner("Summarizing conversation..."):
                try:
                    st.session_state.user_recap = generate_summary(
                        st.session_state.messages[1:]  # Skip initial greeting
                    )
                except APIError as e:
                    st.error(f"Summary error: {e}")

    # Display on-demand recap if generated
    if st.session_state.get("user_recap"):
        st.info(st.session_state.user_recap)

    # Show background memory compaction status
    if st.session_state.get("running_summary"):
        with st.expander("🧠 Active Memory Context"):
            st.caption(
                f"Older messages ({st.session_state.summarized_count} turns) compacted into memory:"
            )
            st.markdown(st.session_state.running_summary)

    st.markdown("---")

    # Reset button
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        reset_chat_state(selected_persona)
        st.rerun()

# ============================================
# APP HEADER
# ============================================
st.markdown(
    "<h3 style='margin-bottom: 0;'>🤖 My Personalized AI Chatbot</h3>",
    unsafe_allow_html=True,
)
st.caption(f"Powered by Google Gemini • Active Persona: **{selected_persona}**")

st.markdown("---")

# ============================================
# DISPLAY CONVERSATION HISTORY
# ============================================
assistant_avatar = PERSONAS[selected_persona]["avatar"]

for msg in st.session_state.messages:
    display_role = "assistant" if msg["role"] == "model" else "user"
    avatar = assistant_avatar if msg["role"] == "model" else "🧑"
    with st.chat_message(display_role, avatar=avatar):
        st.markdown(msg["content"])

# ============================================
# HELPER: STREAM GENERATOR FOR GEMINI
# ============================================
def stream_gemini_response(contents, system_prompt, temp):
    response_stream = client.models.generate_content_stream(
        model=MODEL_ID,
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
    # 1. Add user message to full UI history and display it
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)

    # 2. Automatic Context Compaction:
    # If unsummarized messages exceed MAX_RECENT_MESSAGES, fold older ones into running_summary
    unsummarized_messages = st.session_state.messages[st.session_state.summarized_count :]
    if len(unsummarized_messages) > MAX_RECENT_MESSAGES:
        overflow_count = len(unsummarized_messages) - MAX_RECENT_MESSAGES
        messages_to_compact = unsummarized_messages[:overflow_count]
        try:
            st.session_state.running_summary = generate_summary(
                messages_to_compact,
                existing_summary=st.session_state.running_summary,
            )
            st.session_state.summarized_count += overflow_count
        except Exception:
            pass  # Fall back gracefully if compaction fails

    # 3. Build system instruction (base persona + compacted memory if present)
    effective_system_prompt = PERSONAS[selected_persona]["system"]
    if st.session_state.running_summary:
        effective_system_prompt += (
            "\n\n### Summary of Earlier Conversation:\n"
            f"{st.session_state.running_summary}"
        )

    # 4. Send only the recent window of messages to Gemini
    recent_messages = st.session_state.messages[st.session_state.summarized_count :]
    gemini_contents = [
        types.Content(
            role=msg["role"],
            parts=[types.Part.from_text(text=msg["content"])],
        )
        for msg in recent_messages
    ]

    # 5. Stream the response
    with st.chat_message("assistant", avatar=assistant_avatar):
        try:
            full_response = st.write_stream(
                stream_gemini_response(
                    contents=gemini_contents,
                    system_prompt=effective_system_prompt,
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
    "Built with Streamlit & Google Gemini"
    "</div>",
    unsafe_allow_html=True,
)
