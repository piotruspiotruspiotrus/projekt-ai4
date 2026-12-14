import streamlit as st
from ask import answer_question
from config import CHAT_MODEL, EMBED_MODEL, TOP_K

st.set_page_config(page_title="Asystent Notatek (Lokalny RAG)", layout="wide")
st.title("Lokalny Chatbot do Notatek (RAG)")
st.caption(f"Model czatu: `{CHAT_MODEL}` | Embeddingi: `{EMBED_MODEL}` | Top-K: `{TOP_K}`")

question = st.text_input("Zadaj pytanie na podstawie notatek:", placeholder="Np. Czym jest przeuczenie?")

if st.button("Szukaj odpowiedzi") and question.strip():
    with st.spinner("Przeszukuję notatki i generuję odpowiedź..."):
        try:
            result = answer_question(question.strip())
        except Exception as exc:
            st.error(f"Wystąpił błąd: {exc}")
            st.stop()

    st.subheader("Odpowiedź")
    st.write(result["answer"])

    st.subheader("Pobrane fragmenty źródłowe")
    for src in result["sources"]:
        with st.expander(f"[{src['index']}] {src['source']} — chunk #{src['chunk']} (podobieństwo: {src['similarity']})"):
            st.write(src["text"])