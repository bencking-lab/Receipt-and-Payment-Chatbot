from __future__ import annotations

import streamlit as st

from .config import SETTINGS


def require_password_gate() -> None:
    """Render a lightweight password gate if a password is configured."""
    password = SETTINGS.app_password or st.secrets.get("app_password", None)
    if not password:
        return

    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False

    if st.session_state.authenticated:
        return

    st.markdown("## 🔒 Protected application")
    st.write("Enter the application password to continue.")
    entered = st.text_input("Password", type="password", key="app_password_input")
    if st.button("Unlock", type="primary"):
        if entered == password:
            st.session_state.authenticated = True
            st.success("Access granted.")
            st.rerun()
        else:
            st.error("Incorrect password.")
    st.stop()
