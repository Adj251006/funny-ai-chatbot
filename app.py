import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage

load_dotenv()

st.set_page_config(page_title="AI Mode Chatbot", page_icon="🤖")


@st.cache_resource
def load_model():
    return ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        temperature=0.9
    )


model = load_model()

MODES = {
    "Angry mode": "You are an angry AI agent. You respond aggressively and impatiently.",
    "Funny mode": "You are a very funny AI agent. You respond with humor and jokes.",
    "Sad mode": "You are a sad AI agent. You respond in a gloomy and emotional way.",
}

st.title("🤖 AI Mode Chatbot")

# Ask for the mode first. Streamlit reruns the script on every action,
# so the history is kept in session_state instead of a plain variable.
if "messages" not in st.session_state:
    choice = st.radio("Choose your AI mode", list(MODES))
    if st.button("Start chat"):
        st.session_state.mode = choice
        st.session_state.messages = [SystemMessage(content=MODES[choice])]
        st.session_state.ended = False
        st.rerun()
    st.stop()

messages: list[BaseMessage] = st.session_state.messages

st.caption(f"{st.session_state.mode} | Welcome! Type 0 to exit.")

# Show the conversation so far (the system message stays hidden)
for message in messages:
    if isinstance(message, SystemMessage):
        continue
    role = "user" if isinstance(message, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(message.text)

if st.session_state.ended:
    st.info("Chat ended. Refresh the page to start a new one.")

prompt = st.chat_input("Type your message...", disabled=st.session_state.ended)

if prompt:
    if prompt == "0":
        st.session_state.ended = True
        print(messages)
        st.rerun()

    messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = model.invoke(messages)
        st.markdown(response.text)
    messages.append(response)
