"""
Streamlit + OpenAI 챗봇 (Streamlit Community Cloud 배포용)
로컬: streamlit run app.py
Cloud: Repository 연결 후 Main file path 를 app.py 로 지정
"""

from __future__ import annotations

import os
from typing import Generator

import streamlit as st
from openai import OpenAI


def _resolve_api_key() -> str | None:
    try:
        return st.secrets["OPENAI_API_KEY"]
    except (FileNotFoundError, KeyError):
        return os.environ.get("OPENAI_API_KEY")


def _resolve_model() -> str:
    try:
        m = st.secrets.get("OPENAI_MODEL")
        if m:
            return str(m).strip()
    except FileNotFoundError:
        pass
    return os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"


def _get_client() -> OpenAI:
    api_key = _resolve_api_key()
    if not api_key or not api_key.strip():
        st.error(
            "API 키가 없습니다. "
            "로컬에서는 `.streamlit/secrets.toml` 에 `OPENAI_API_KEY` 를 넣거나 "
            "환경 변수 `OPENAI_API_KEY` 를 설정하세요. "
            "Streamlit Cloud 에서는 앱 **Secrets** 에 동일 항목을 추가하세요."
        )
        st.stop()
    return OpenAI(api_key=api_key.strip())


def _stream_chat(
    client: OpenAI, model: str, messages: list[dict]
) -> Generator[str, None, None]:
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            yield delta


def main() -> None:
    st.set_page_config(
        page_title="OpenAI 챗봇",
        page_icon="🤖",
        layout="centered",
    )

    st.title("🤖 OpenAI 챗봇")
    st.caption("Streamlit Community Cloud 배포 · 스트리밍 응답")

    model = _resolve_model()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    client = _get_client()

    if prompt := st.chat_input("메시지를 입력하세요"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            api_messages = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages
            ]
            full = st.write_stream(_stream_chat(client, model, api_messages))
        st.session_state.messages.append({"role": "assistant", "content": full})


if __name__ == "__main__":
    main()
