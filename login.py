"""Optional authentication placeholder module.

Phase 1 note:
- Public demo access is enabled by default in ``app.py`` — no login is required.
- All hardcoded demo credentials have been removed.
- If optional authentication is needed in a future private deployment, configure
  hashed credentials via Streamlit Secrets (``st.secrets``) or OIDC
  (``st.login`` / ``st.logout``) instead of storing passwords in source code.
"""

from __future__ import annotations

import streamlit as st


def login_page() -> None:
    """Informational stub retained only for backward-compatible imports."""
    st.info(
        "Authentication is disabled for the public demo. "
        "Launch `streamlit run app.py` to open Finance Impact Analyzer directly.",
        title="Public access enabled",
    )


if __name__ == "__main__":
    st.set_page_config(
        page_title="Finance Impact Analyzer",
        layout="centered",
    )
    login_page()
