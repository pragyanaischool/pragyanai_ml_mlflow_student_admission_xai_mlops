import streamlit as st
import bcrypt

def get_users():
    try: return {k: dict(v) for k, v in st.secrets.get("auth", {}).get("users", {}).items()}
    except Exception: return {}

def verify_password(password, password_hash):
    try: return bcrypt.checkpw(password.encode(), password_hash.encode())
    except (ValueError, TypeError, AttributeError): return False

def authenticate_user(username, password):
    user = get_users().get(username)
    if user and user.get("password_hash") and verify_password(password, user["password_hash"]):
        return {"username": username, "role": user.get("role", "user")}
    return None

def initialize_auth():
    st.session_state.setdefault("authenticated", False)
    st.session_state.setdefault("user", None)

def login(username, password):
    initialize_auth()
    user = authenticate_user(username.strip(), password)
    if not user: return False
    st.session_state["authenticated"], st.session_state["user"] = True, user
    return True

def login_form():
    initialize_auth()
    if st.session_state["authenticated"]: return True
    st.title("Student Admission XAI + MLOps")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login", use_container_width=True)
    if submitted:
        if login(username, password): st.rerun()
        st.error("Invalid username or password.")
    return bool(st.session_state["authenticated"])

def current_user():
    initialize_auth()
    return st.session_state["user"] if st.session_state["authenticated"] else None

def current_role():
    user = current_user()
    return user.get("role") if user else None

def is_admin(): return current_role() == "admin"
def has_role(required_role): return current_role() == required_role

def require_login():
    if not current_user():
        st.warning("Please log in.")
        st.stop()

def require_admin():
    require_login()
    if not is_admin():
        st.error("Administrator access required.")
        st.stop()

def logout():
    st.session_state["authenticated"], st.session_state["user"] = False, None
    st.rerun()

def logout_button():
    user = current_user()
    if user:
        st.sidebar.caption(f"{user['username']} ({user['role']})")
        if st.sidebar.button("Logout", use_container_width=True): logout()

def generate_password_hash(password):
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
