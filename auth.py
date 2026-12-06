
"""
PragyanAI - Authentication and Authorization
=============================================

Features:
    1. Secure password hashing with bcrypt
    2. Password verification
    3. Streamlit login interface
    4. Logout functionality
    5. Admin and user roles
    6. Session-based authentication
    7. User registration (optional)
    8. Role-based access control
    9. Login attempt limiting within a session

Configuration:
    Add users to .streamlit/secrets.toml

Example:

    [auth.users.admin]
    password_hash = "$2b$12$YOUR_BCRYPT_HASH"
    role = "admin"

    [auth.users.operator]
    password_hash = "$2b$12$YOUR_BCRYPT_HASH"
    role = "user"

Usage:

    from auth import login_form, logout, current_user

    user = login_form()

    if user:
        print(user["username"])
        print(user["role"])
"""

from __future__ import annotations

import os
import re
import logging
from typing import Optional

import bcrypt
import streamlit as st


# =========================================================
# 1. CONFIGURATION
# =========================================================

logger = logging.getLogger(__name__)

MAX_LOGIN_ATTEMPTS = 5

LOCKOUT_MESSAGE = (
    "Too many unsuccessful login attempts. "
    "Please refresh the application or contact the administrator."
)

ALLOW_REGISTRATION = (
    os.getenv("ALLOW_USER_REGISTRATION", "false").lower()
    in ("true", "1", "yes")
)

SESSION_AUTH_KEY = "authenticated"

SESSION_USER_KEY = "user"

SESSION_ATTEMPTS_KEY = "login_attempts"

SESSION_LOCKED_KEY = "login_locked"


# =========================================================
# 2. SESSION INITIALIZATION
# =========================================================

def initialize_auth_session() -> None:
    """
    Initialize authentication-related Streamlit session state.
    """

    defaults = {
        SESSION_AUTH_KEY: False,
        SESSION_USER_KEY: None,
        SESSION_ATTEMPTS_KEY: 0,
        SESSION_LOCKED_KEY: False,
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value


# =========================================================
# 3. PASSWORD HASH GENERATION
# =========================================================

def generate_password_hash(
    password: str,
    rounds: int = 12,
) -> str:
    """
    Generate a bcrypt password hash.

    Args:
        password: Plain-text password.
        rounds: bcrypt cost factor.

    Returns:
        bcrypt hash string.

    Example:
        print(generate_password_hash("StrongPassword123"))
    """

    if not isinstance(password, str):
        raise TypeError("Password must be a string.")

    if not password:
        raise ValueError("Password cannot be empty.")

    if len(password.encode("utf-8")) > 72:
        raise ValueError(
            "bcrypt supports passwords up to 72 bytes. "
            "Use a shorter password."
        )

    if not 10 <= rounds <= 16:
        raise ValueError(
            "bcrypt rounds must be between 10 and 16."
        )

    salt = bcrypt.gensalt(
        rounds=rounds
    )

    hashed = bcrypt.hashpw(
        password.encode("utf-8"),
        salt,
    )

    return hashed.decode("utf-8")


# =========================================================
# 4. PASSWORD VERIFICATION
# =========================================================

def verify_password(
    password: str,
    password_hash: str,
) -> bool:
    """
    Verify a password against a bcrypt hash.
    """

    if not password or not password_hash:
        return False

    try:

        return bcrypt.checkpw(
            password.encode("utf-8"),
            password_hash.encode("utf-8"),
        )

    except (
        ValueError,
        TypeError,
        UnicodeError,
    ):

        logger.warning(
            "Password verification failed due to invalid hash."
        )

        return False


# =========================================================
# 5. LOAD USER CONFIGURATION
# =========================================================

def get_users() -> dict:
    """
    Load users from Streamlit secrets.

    Expected format:

        [auth.users.admin]
        password_hash = "..."
        role = "admin"

        [auth.users.operator]
        password_hash = "..."
        role = "user"

    Environment variables are not used as a general
    multi-user database.
    """

    try:

        users = st.secrets["auth"]["users"]

        result = {}

        for username, user_data in users.items():

            password_hash = user_data.get(
                "password_hash",
                "",
            )

            role = str(
                user_data.get(
                    "role",
                    "user",
                )
            ).lower()

            if role not in ("admin", "user"):
                logger.warning(
                    "Invalid role configured for user %s",
                    username,
                )
                continue

            if not password_hash:
                continue

            result[str(username)] = {
                "password_hash": str(password_hash),
                "role": role,
                "active": bool(
                    user_data.get("active", True)
                ),
            }

        return result

    except Exception:

        logger.exception(
            "Unable to load authentication configuration."
        )

        return {}


# =========================================================
# 6. AUTHENTICATE USER
# =========================================================

def authenticate_user(
    username: str,
    password: str,
) -> Optional[dict]:
    """
    Authenticate user credentials.

    Returns:
        {
            "username": "...",
            "role": "admin"
        }

        or None if authentication fails.
    """

    if not username or not password:
        return None

    users = get_users()

    user_data = users.get(username.strip())

    if not user_data:
        return None

    if not user_data.get("active", True):
        return None

    password_hash = user_data["password_hash"]

    if verify_password(
        password,
        password_hash,
    ):

        return {
            "username": username.strip(),
            "role": user_data["role"],
        }

    return None


# =========================================================
# 7. SET AUTHENTICATED SESSION
# =========================================================

def set_authenticated_user(
    user: dict,
) -> None:
    """
    Store authenticated user information in Streamlit session.
    """

    initialize_auth_session()

    st.session_state[SESSION_AUTH_KEY] = True

    st.session_state[SESSION_USER_KEY] = {
        "username": user["username"],
        "role": user["role"],
    }

    st.session_state[SESSION_ATTEMPTS_KEY] = 0

    st.session_state[SESSION_LOCKED_KEY] = False


# =========================================================
# 8. CURRENT USER
# =========================================================

def current_user() -> Optional[dict]:
    """
    Return current authenticated user.

    Returns:
        {
            "username": "...",
            "role": "admin"
        }

        or None.
    """

    initialize_auth_session()

    if not st.session_state.get(
        SESSION_AUTH_KEY,
        False,
    ):
        return None

    return st.session_state.get(
        SESSION_USER_KEY
    )


# =========================================================
# 9. AUTHENTICATION STATUS
# =========================================================

def is_authenticated() -> bool:
    """
    Check whether the current session is authenticated.
    """

    initialize_auth_session()

    return bool(
        st.session_state.get(
            SESSION_AUTH_KEY,
            False,
        )
    )


# =========================================================
# 10. ROLE CHECKING
# =========================================================

def has_role(
    required_role: str,
) -> bool:
    """
    Check whether current user has the required role.

    Admin users are allowed to access user-level functions.
    """

    user = current_user()

    if not user:
        return False

    user_role = user.get("role", "user").lower()

    required_role = required_role.lower()

    if user_role == "admin":
        return True

    return user_role == required_role


def is_admin() -> bool:
    """
    Check whether the current user is an administrator.
    """

    user = current_user()

    return bool(
        user
        and user.get("role", "").lower() == "admin"
    )


def require_role(
    required_role: str,
) -> None:
    """
    Stop execution if the user does not have the required role.
    """

    if not has_role(required_role):

        st.error(
            "You do not have permission to access this feature."
        )

        st.stop()


# =========================================================
# 11. LOGIN ATTEMPT LIMITING
# =========================================================

def register_failed_attempt() -> None:
    """
    Count failed login attempts within the current session.
    """

    initialize_auth_session()

    attempts = st.session_state.get(
        SESSION_ATTEMPTS_KEY,
        0,
    )

    attempts += 1

    st.session_state[SESSION_ATTEMPTS_KEY] = attempts

    if attempts >= MAX_LOGIN_ATTEMPTS:

        st.session_state[SESSION_LOCKED_KEY] = True


def is_login_locked() -> bool:
    """
    Check whether the session has reached the attempt limit.
    """

    initialize_auth_session()

    return bool(
        st.session_state.get(
            SESSION_LOCKED_KEY,
            False,
        )
    )


# =========================================================
# 12. LOGIN FORM
# =========================================================

def login_form() -> bool:
    """
    Display login interface.

    Returns:
        True if authenticated.
        False otherwise.

    Compatible with:

        user = login_form()

    The function returns a boolean for compatibility
    with the app.py integration.
    """

    initialize_auth_session()

    if is_authenticated():
        return True

    st.subheader("🔐 Secure Login")

    st.write(
        "Please sign in to access the admission intelligence dashboard."
    )

    if is_login_locked():

        st.error(LOCKOUT_MESSAGE)

        st.stop()

    with st.form("login_form"):

        username = st.text_input(
            "Username",
            placeholder="Enter your username",
            max_chars=100,
        )

        password = st.text_input(
            "Password",
            type="password",
            placeholder="Enter your password",
        )

        submitted = st.form_submit_button(
            "Login",
            use_container_width=True,
            type="primary",
        )

    if submitted:

        if not username.strip() or not password:

            st.warning(
                "Please enter both username and password."
            )

            return False

        user = authenticate_user(
            username,
            password,
        )

        if user:

            set_authenticated_user(user)

            logger.info(
                "Successful login for configured user."
            )

            st.success("Login successful.")

            st.rerun()

        else:

            register_failed_attempt()

            remaining = max(
                0,
                MAX_LOGIN_ATTEMPTS
                - st.session_state[SESSION_ATTEMPTS_KEY],
            )

            logger.warning(
                "Unsuccessful login attempt."
            )

            if is_login_locked():

                st.error(LOCKOUT_MESSAGE)

            else:

                st.error(
                    "Invalid username or password. "
                    f"Attempts remaining: {remaining}"
                )

    return is_authenticated()


# =========================================================
# 13. LOGOUT
# =========================================================

def logout() -> None:
    """
    Log out the current user and clear authentication state.
    """

    initialize_auth_session()

    st.session_state[SESSION_AUTH_KEY] = False

    st.session_state[SESSION_USER_KEY] = None

    st.session_state[SESSION_ATTEMPTS_KEY] = 0

    st.session_state[SESSION_LOCKED_KEY] = False

    # Clear user-specific prediction information.
    user_specific_keys = [
        "last_input",
        "last_prediction",
        "last_probability",
        "last_explanation",
        "last_record_id",
    ]

    for key in user_specific_keys:

        if key in st.session_state:
            del st.session_state[key]

    logger.info("User logged out.")

    st.rerun()


# =========================================================
# 14. ADMIN USER CREATION HELPER
# =========================================================

def create_user_config(
    username: str,
    password: str,
    role: str = "user",
) -> dict:
    """
    Generate a user configuration entry.

    This function does not save the user to secrets.toml.
    It returns a configuration dictionary for an administrator
    to store securely.

    Example:
        create_user_config(
            "operator",
            "StrongPassword123",
            "user"
        )
    """

    username = username.strip()

    role = role.lower()

    if not username:
        raise ValueError("Username cannot be empty.")

    if not re.fullmatch(
        r"[A-Za-z0-9_.-]{3,50}",
        username,
    ):
        raise ValueError(
            "Username must contain 3-50 characters "
            "using letters, numbers, dots, underscores "
            "or hyphens."
        )

    if role not in ("admin", "user"):
        raise ValueError(
            "Role must be 'admin' or 'user'."
        )

    password_hash = generate_password_hash(
        password
    )

    return {
        "password_hash": password_hash,
        "role": role,
        "active": True,
    }


# =========================================================
# 15. REGISTRATION INTERFACE
# =========================================================

def registration_form() -> None:
    """
    Optional self-registration interface.

    Disabled by default. Enable with:
        ALLOW_USER_REGISTRATION=true

    This demo helper does not persist accounts.
    A database-backed account service is needed for
    production registration.
    """

    if not ALLOW_REGISTRATION:
        return

    st.subheader("Create Account")

    st.info(
        "Registration is enabled, but account persistence "
        "must be configured before accepting registrations."
    )

    st.warning(
        "This demo does not automatically add users to "
        "Streamlit secrets or a user database."
    )


# =========================================================
# 16. AUTHENTICATION GUARD
# =========================================================

def require_login() -> dict:
    """
    Ensure user is logged in.

    Returns authenticated user or stops the application.
    """

    if not is_authenticated():

        st.warning(
            "Please log in to continue."
        )

        login_form()

        st.stop()

    user = current_user()

    if not user:
        st.error("Invalid authentication session.")
        st.stop()

    return user


# =========================================================
# 17. STANDALONE TEST
# =========================================================

if __name__ == "__main__":

    print("\nPASSWORD HASH GENERATION")
    print("=" * 50)

    demo_password = "ChangeThisStrongPassword123!"

    password_hash = generate_password_hash(
        demo_password
    )

    print("Generated bcrypt hash:")
    print(password_hash)

    print("\nPASSWORD VERIFICATION")
    print("=" * 50)

    print(
        verify_password(
            demo_password,
            password_hash,
        )
    )
