
import streamlit as st
import bcrypt


# ============================================================
# USER CONFIGURATION
# ============================================================

def get_users():

    """
    Load users from Streamlit secrets.

    Example secrets.toml:

    [auth.users.admin]
    password_hash = "$2b$12$..."
    role = "admin"

    [auth.users.operator]
    password_hash = "$2b$12$..."
    role = "user"
    """

    try:

        auth_config = st.secrets.get(
            "auth", {}
        )

        users_config = auth_config.get(
            "users", {}
        )

        return {
            username: dict(user_config)
            for username, user_config in users_config.items()
        }

    except Exception:

        return {}


# ============================================================
# PASSWORD VERIFICATION
# ============================================================

def verify_password(
    password,
    password_hash
):

    """
    Verify password using bcrypt.
    """

    try:

        return bcrypt.checkpw(
            password.encode("utf-8"),
            password_hash.encode("utf-8")
        )

    except (ValueError, TypeError):

        return False


# ============================================================
# AUTHENTICATE USER
# ============================================================

def authenticate_user(
    username,
    password
):

    """
    Validate user credentials.

    Returns:
        User dictionary if valid.
        None if invalid.
    """

    users = get_users()

    user = users.get(username)

    if not user:
        return None

    password_hash = user.get(
        "password_hash"
    )

    if not password_hash:
        return None

    if verify_password(
        password,
        password_hash
    ):

        return {
            "username": username,
            "role": user.get(
                "role", "user"
            )
        }

    return None


# ============================================================
# SESSION INITIALIZATION
# ============================================================

def initialize_auth():

    """
    Initialize authentication session variables.
    """

    if "authenticated" not in st.session_state:

        st.session_state.authenticated = False

    if "user" not in st.session_state:

        st.session_state.user = None


# ============================================================
# LOGIN
# ============================================================

def login(
    username,
    password
):

    """
    Authenticate and establish session.
    """

    initialize_auth()

    user = authenticate_user(
        username,
        password
    )

    if user:

        st.session_state.authenticated = True

        st.session_state.user = user

        return True

    return False


# ============================================================
# LOGIN FORM
# ============================================================

def login_form():

    """
    Display Streamlit login form.

    Returns:
        True if login successful.
        False otherwise.
    """

    initialize_auth()

    if st.session_state.authenticated:

        return True

    st.title("Student Admission XAI + MLOps")

    st.subheader("Login")

    with st.form("login_form"):

        username = st.text_input(
            "Username"
        )

        password = st.text_input(
            "Password",
            type="password"
        )

        submitted = st.form_submit_button(
            "Login",
            use_container_width=True
        )

        if submitted:

            if login(
                username.strip(),
                password
            ):

                st.success(
                    "Login successful"
                )

                st.rerun()

            else:

                st.error(
                    "Invalid username or password"
                )

    return st.session_state.authenticated


# ============================================================
# CURRENT USER
# ============================================================

def current_user():

    """
    Get currently authenticated user.
    """

    initialize_auth()

    if st.session_state.authenticated:

        return st.session_state.user

    return None


# ============================================================
# CURRENT ROLE
# ============================================================

def current_role():

    """
    Get current user's role.
    """

    user = current_user()

    if user:

        return user.get(
            "role", "user"
        )

    return None


# ============================================================
# ROLE CHECK
# ============================================================

def has_role(required_role):

    """
    Check whether current user has a specific role.
    """

    role = current_role()

    return role == required_role


# ============================================================
# ADMIN CHECK
# ============================================================

def is_admin():

    """
    Check whether current user is an administrator.
    """

    return has_role("admin")


# ============================================================
# AUTHORIZATION CHECK
# ============================================================

def require_login():

    """
    Stop execution if user is not authenticated.
    """

    if not current_user():

        st.warning(
            "Please login to access this page."
        )

        st.stop()


def require_admin():

    """
    Stop execution if user is not an administrator.
    """

    require_login()

    if not is_admin():

        st.error(
            "Administrator access required."
        )

        st.stop()


# ============================================================
# LOGOUT
# ============================================================

def logout():

    """
    Clear authentication session.
    """

    for key in [
        "authenticated",
        "user"
    ]:

        if key in st.session_state:

            del st.session_state[key]

    st.rerun()


# ============================================================
# LOGOUT BUTTON
# ============================================================

def logout_button():

    """
    Display logout button in Streamlit sidebar.
    """

    user = current_user()

    if user:

        st.sidebar.markdown(
            f"**User:** {user['username']}"
        )

        st.sidebar.markdown(
            f"**Role:** {user['role']}"
        )

        if st.sidebar.button(
            "Logout",
            use_container_width=True
        ):

            logout()


# ============================================================
# PASSWORD HASH GENERATOR
# ============================================================

def generate_password_hash(password):

    """
    Generate bcrypt password hash.

    Run this locally to generate a password hash
    before adding it to Streamlit secrets.
    """

    password_hash = bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt()
    )

    return password_hash.decode("utf-8")
