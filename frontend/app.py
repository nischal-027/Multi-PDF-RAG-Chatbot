import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
HISTORY_LIMIT = 6  # messages sent to the backend for follow-up questions

st.set_page_config(page_title="Document Q&A", page_icon="📄", layout="centered")

st.session_state.setdefault("messages", [])
st.session_state.setdefault("uploader_key", 0)
st.session_state.setdefault("notices", [])


# ---------- Backend calls ----------

def api(method, path, timeout=30, **kwargs):
    """Call the backend and return JSON, or raise RuntimeError with a readable message."""
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=timeout, **kwargs)
    except requests.ConnectionError:
        raise RuntimeError(f"Cannot reach the backend at {API_URL}. Is it running?")
    except requests.Timeout:
        raise RuntimeError("The backend took too long to respond. Try again.")

    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"Error {response.status_code}: {detail}")

    return response.json()


def upload(files):
    payload = [("files", (f.name, f.getvalue(), "application/pdf")) for f in files]
    result = api("POST", "/documents/upload", files=payload, timeout=300)

    notices = []
    for doc in result["documents"]:
        if doc.get("already_indexed"):
            notices.append(("info", f"{doc['filename']} was already uploaded."))
        else:
            notices.append(("success", f"Uploaded {doc['filename']}."))
    for doc in result["failed_documents"]:
        notices.append(("error", f"{doc['filename']}: {doc['error']}"))
    return notices


def show_sources(sources):
    if not sources:
        return
    with st.expander("Passages searched"):
        for s in sources:
            st.caption(f"{s['filename']}, page {s['page_number']}")


# ---------- Sidebar: documents ----------

selected = []

with st.sidebar:
    st.header("Your documents")

    files = st.file_uploader(
        "Add PDF files (10 MB each)",
        type="pdf",
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )

    if st.button("Upload files", disabled=not files, type="primary", use_container_width=True):
        try:
            with st.spinner("Reading and indexing your files..."):
                st.session_state.notices = upload(files)
            st.session_state.uploader_key += 1  # clears the uploader
            st.rerun()
        except RuntimeError as e:
            st.error(str(e))

    for kind, text in st.session_state.notices:
        getattr(st, kind)(text)
    st.session_state.notices = []

    try:
        documents = api("GET", "/documents")
    except RuntimeError as e:
        st.error(str(e))
        st.stop()

    names = {d["document_id"]: d["filename"] for d in documents}

    if names:
        # Drop selections that point to deleted documents
        st.session_state.selected_docs = [
            i for i in st.session_state.get("selected_docs", []) if i in names
        ]

        selected = st.multiselect(
            "Search only these files",
            options=list(names),
            format_func=lambda i: f"{names[i]} ({i[:4]})",
            key="selected_docs",
            placeholder="All files",
        )

        with st.expander(f"Manage files ({len(names)})"):
            for doc_id, filename in names.items():
                name_col, button_col = st.columns([3, 2])
                name_col.write(filename)
                if button_col.button("Delete", key=f"delete_{doc_id}"):
                    try:
                        api("DELETE", f"/documents/{doc_id}")
                        st.session_state.notices = [("success", f"Deleted {filename}.")]
                        st.rerun()
                    except RuntimeError as e:
                        st.error(str(e))

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ---------- Main: chat ----------

st.title("Ask your documents")

if not names:
    st.info("Upload one or more PDFs in the sidebar to start asking questions.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources"))

question = st.chat_input("Ask a question about your files", disabled=not names)

if question:
    with st.chat_message("user"):
        st.markdown(question)

    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[-HISTORY_LIMIT:]
    ]

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your documents..."):
                result = api(
                    "POST",
                    "/chat",
                    timeout=120,
                    json={
                        "question": question,
                        "document_ids": selected or None,
                        "chat_history": history,
                    },
                )
        except RuntimeError as e:
            # Failed turns are not saved, so they never enter the history
            st.error(str(e))
        else:
            st.markdown(result["answer"])
            show_sources(result["sources"])
            st.session_state.messages += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": result["answer"], "sources": result["sources"]},
            ]