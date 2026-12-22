import os
import time
import streamlit as st

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="LLM Comparison Playground",
    page_icon="🤖",
    layout="wide"
)

load_dotenv()

MODEL_CONFIG = {
    "Gemini 3.8 Flash": {
        "model": "gemini-3.8-flash",
        "model_provider": "google_genai",
        "api_key": "GOOGLE_API_KEY"
    },

    "Groq GPT-OSS 20B": {
        "model": "openai/gpt-oss-20b",
        "model_provider": "groq",
        "api_key": "GROQ_API_KEY"
    },

    "Google AI Studio Gemini 2.5 Flash": {
        "model": "gemini-2.5-flash",
        "model_provider": "google_genai",
        "api_key": "GOOGLE_API_KEY"
    }
}


# ==========================================
# 2. DYNAMIC LANGCHAIN MODEL
# ==========================================

dynamic_llm = init_chat_model(
    configurable_fields=(
        "model",
        "model_provider",
        "temperature"
    )
)


# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def check_api_key(provider):

    if provider == "google_genai":
        return (
            os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        )

    elif provider == "groq":
        return os.getenv("GROQ_API_KEY")

    return None


# ==========================================
# 4. SESSION STATE
# ==========================================

if "comparison_results" not in st.session_state:
    st.session_state.comparison_results = {}

if "last_prompt" not in st.session_state:
    st.session_state.last_prompt = ""


# ==========================================
# 5. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main-title {
    font-size: 34px;
    font-weight: 700;
    margin-bottom: 0px;
}

.sub-title {
    color: gray;
    font-size: 15px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 6. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("⚙️ Settings")

    st.subheader("Choose AI Models")

    selected_models = st.multiselect(
        "Select models to compare",
        options=list(MODEL_CONFIG.keys()),
        placeholder="Choose models..."
    )

    st.divider()

    st.subheader("Model Parameters")

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.7,
        step=0.1
    )

    st.caption(
        "Lower temperature produces more predictable "
        "responses. Higher values allow more variation."
    )

    st.divider()

    st.markdown("### About")

    st.caption(
        "Compare different LLM providers "
        "using the same prompt."
    )


# ==========================================
# 7. MAIN PAGE
# ==========================================

st.markdown(
    '<p class="main-title">🤖 LLM Comparison Playground</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="sub-title">One prompt. Multiple models. Different perspectives.</p>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 8. USER PROMPT
# ==========================================

st.subheader("💬 Enter Your Prompt")

user_prompt = st.text_area(
    "Your Question",
    placeholder="Ask anything... For example: Explain React hooks with practical examples.",
    height=140,
    label_visibility="collapsed"
)


# ==========================================
# 9. COMPARE BUTTON
# ==========================================

compare_button = st.button(
    "🚀 Compare Responses",
    type="primary",
    use_container_width=True
)


if compare_button:

    if not selected_models:

        st.warning("Please select at least one model.")

        st.session_state.comparison_results = {}

    elif not user_prompt.strip():

        st.warning("Please enter your prompt.")

        st.session_state.comparison_results = {}

    else:

        # Clear previous results before a new comparison
        st.session_state.comparison_results = {}

        # Save the prompt used for this comparison
        st.session_state.last_prompt = user_prompt

        # Loop through only selected models
        for model_name in selected_models:

            model_info = MODEL_CONFIG[model_name]

            provider = model_info["model_provider"]

            # Check API key for the selected provider
            api_key = check_api_key(provider)

            if not api_key:

                if provider == "google_genai":
                    missing_key = "GOOGLE_API_KEY or GEMINI_API_KEY"

                elif provider == "groq":
                    missing_key = "GROQ_API_KEY"

                else:
                    missing_key = "Required API key"

                st.session_state.comparison_results[model_name] = {
                    "error": f"Missing {missing_key} in your .env file."
                }

                continue

            # Invoke the selected model
            try:

                with st.spinner(f"Getting response from {model_name}..."):

                    start_time = time.perf_counter()

                    response = dynamic_llm.invoke(
                        user_prompt,
                        config={
                            "configurable": {
                                "model": model_info["model"],
                                "model_provider": provider,
                                "temperature": temperature
                            }
                        }
                    )

                    end_time = time.perf_counter()

                    response_time = end_time - start_time

                # Store successful response
                st.session_state.comparison_results[model_name] = {
                    "content": response.text,
                    "response_time": response_time
                }

            except Exception as e:

                # Store error without stopping other models
                st.session_state.comparison_results[model_name] = {
                    "error": str(e)
                }


# ==========================================
# 10. DISPLAY MODEL RESPONSES
# ==========================================

st.divider()

st.subheader("📊 Model Responses")


results = st.session_state.comparison_results


if results:

    st.caption(
        f"Results for prompt: {st.session_state.last_prompt}"
    )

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
                        f"⏱️ Response time: "
                        f"{result['response_time']:.2f} seconds"
                    )

elif selected_models:

    st.info(
        "Your selected models are ready. "
        "Enter a prompt and click Compare Responses."
    )

else:

    st.info(
        "👈 Select at least one AI model from the sidebar "
        "to get started."
    )
