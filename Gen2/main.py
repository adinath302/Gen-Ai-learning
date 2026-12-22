import os
import time

import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model


# ==========================================
# 1. PAGE CONFIGURATION AND ENVIRONMENT
# ==========================================

st.set_page_config(
    page_title="LLM Comparison Playground",
    page_icon="🤖",
    layout="wide",
)

load_dotenv()

# ==========================================
# 2. MODEL CONFIGURATION
# ==========================================

MODEL_CONFIG = {
    "Gemini 3.8 Flash": {
        "model": "gemini-3.8-flash",
        "model_provider": "google_genai",
    },
    "Groq GPT-OSS 20B": {
        "model": "openai/gpt-oss-20b",
        "model_provider": "groq",
    },
    "Google AI Studio Gemini 2.5 Flash": {
        "model": "gemini-2.5-flash",
        "model_provider": "google_genai",
    },
}


# ==========================================
# 3. DYNAMIC LANGCHAIN MODEL
# ==========================================

# Create one configurable chat-model wrapper. The actual model and provider
# are selected when invoke() is called.
dynamic_llm = init_chat_model(
    configurable_fields=("model", "model_provider", "temperature")
)


# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================

def check_api_key(provider: str) -> str | None:
    """Return the API key configured for the requested provider."""
    if provider == "google_genai":
        return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

    if provider == "groq":
        return os.getenv("GROQ_API_KEY")

    return None


def missing_key_name(provider: str) -> str:
    """Return a helpful environment-variable name for error messages."""
    if provider == "google_genai":
        return "GOOGLE_API_KEY (or GEMINI_API_KEY)"

    if provider == "groq":
        return "GROQ_API_KEY"

    return "the API key required by this provider"


# ==========================================
# 5. SESSION STATE
# ==========================================

if "comparison_results" not in st.session_state:
    st.session_state.comparison_results = {}

if "last_prompt" not in st.session_state:
    st.session_state.last_prompt = ""


# ==========================================
# 6. CUSTOM STYLING
# ==========================================

st.markdown(
    """
    <style>
        .main-title {
            font-size: 34px;
            font-weight: 700;
            margin-bottom: 0;
        }

        .sub-title {
            color: gray;
            font-size: 15px;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 12px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# 7. SIDEBAR SETTINGS
# ==========================================

with st.sidebar:
    st.title("⚙️ Settings")
    st.subheader("Choose AI Models")

    selected_models = st.multiselect(
        "Select models to compare",
        options=list(MODEL_CONFIG.keys()),
        placeholder="Choose models...",
    )

    st.divider()
    st.subheader("Model Parameters")

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.7,
        step=0.1,
    )

    st.caption(
        "Lower temperature generally produces more predictable responses. "
        "Higher values allow more variation. Model support may vary."
    )

    st.divider()
    st.markdown("### About")
    st.caption("Compare different LLM providers using the same prompt.")


# ==========================================
# 8. MAIN PAGE AND USER PROMPT
# ==========================================

st.markdown(
    '<p class="main-title">🤖 LLM Comparison Playground</p>',
    unsafe_allow_html=True,
)

st.markdown(
    '<p class="sub-title">One prompt. Multiple models. Different perspectives.</p>',
    unsafe_allow_html=True,
)

st.divider()
st.subheader("💬 Enter Your Prompt")

user_prompt = st.text_area(
    "Your Question",
    placeholder=(
        "Ask anything... For example: Explain React hooks "
        "with practical examples."
    ),
    height=140,
    label_visibility="collapsed",
)

compare_button = st.button(
    "🚀 Compare Responses",
    type="primary",
    use_container_width=True,
)


# ==========================================
# 9. RUN SELECTED MODELS
# ==========================================

if compare_button:
    if not selected_models:
        st.session_state.comparison_results = {}
        st.warning("Please select at least one model.")

    elif not user_prompt.strip():
        st.session_state.comparison_results = {}
        st.warning("Please enter a prompt.")

    else:
        # Clear results from the previous comparison.
        st.session_state.comparison_results = {}
        st.session_state.last_prompt = user_prompt.strip()

        # Invoke each selected model independently. A failure in one model
        # will not prevent the remaining selected models from running.
        for model_name in selected_models:
            model_info = MODEL_CONFIG[model_name]
            provider = model_info["model_provider"]
            api_key = check_api_key(provider)

            if not api_key:
                st.session_state.comparison_results[model_name] = {
                    "error": f"Missing {missing_key_name(provider)} in your .env file."
                }
                continue

            try:
                with st.spinner(f"Getting response from {model_name}..."):
                    start_time = time.perf_counter()

                    response = dynamic_llm.invoke(
                        user_prompt.strip(),
                        config={
                            "configurable": {
                                "model": model_info["model"],
                                "model_provider": provider,
                                "temperature": temperature,
                            }
                        },
                    )

                    response_time = time.perf_counter() - start_time

                st.session_state.comparison_results[model_name] = {
                    "content": response.text,
                    "response_time": response_time,
                }

            except Exception as exc:
                st.session_state.comparison_results[model_name] = {
                    "error": str(exc)
                }


# ==========================================
# 10. DISPLAY MODEL RESPONSES
# ==========================================

st.divider()
st.subheader("📊 Model Responses")

results = st.session_state.comparison_results

if results:
    st.caption(f"Results for prompt: {st.session_state.last_prompt}")

    response_columns = st.columns(len(results))

    for index, (model_name, result) in enumerate(results.items()):
        with response_columns[index]:
            with st.container(border=True):
                st.markdown(f"### {model_name}")

                if "error" in result:
                    st.error(result["error"])
                else:
                    st.write(result["content"])
                    st.divider()
                    st.caption(
                        f"⏱️ Response time: {result['response_time']:.2f} seconds"
                    )

elif selected_models:
    st.info(
        "Your selected models are ready. Enter a prompt and click "
        "Compare Responses."
    )

else:
    st.info(
        "👈 Select at least one AI model from the sidebar to get started."
    )
