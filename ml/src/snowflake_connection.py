
import os
import re
from pathlib import Path

import yaml
import snowflake.connector


PROFILE_PATH = Path.home() / ".dbt" / "profiles.yml"
PROFILE_NAME = "patientflow_dbt"
TARGET_NAME = "dev"


def load_snowflake_config():
    """Load Snowflake configuration from the existing dbt profile."""

    if not PROFILE_PATH.exists():
        raise FileNotFoundError("dbt profiles.yml not found.")

    with PROFILE_PATH.open(encoding="utf-8") as file:
        profiles = yaml.safe_load(file)

    config = profiles[PROFILE_NAME]["outputs"][TARGET_NAME]

    return config


def resolve_passphrase(value):
    """Resolve a dbt Jinja environment variable securely."""

    match = re.fullmatch(
        r"""\s*\{\{\s*env_var\(\s*['"]([A-Za-z_][A-Za-z0-9_]*)['"]\s*\)\s*\}\}\s*""",
        value,
    )

    if not match:
        raise ValueError("Unsupported passphrase configuration.")

    variable_name = match.group(1)
    passphrase = os.getenv(variable_name)

    if not passphrase:
        raise EnvironmentError(
            f"Required environment variable is missing: {variable_name}"
        )

    return passphrase


def get_connection():
    """Create a secure Snowflake connection using RSA authentication."""

    config = load_snowflake_config()

    private_key_path = Path(
        os.path.expandvars(config["private_key_path"])
    ).expanduser()

    if not private_key_path.exists():
        raise FileNotFoundError("Snowflake private key not found.")

    passphrase = resolve_passphrase(
        config["private_key_passphrase"]
    )

    connection = snowflake.connector.connect(
        account=config["account"],
        user=config["user"],
        role=config["role"],
        warehouse=config["warehouse"],
        database=config["database"],
        schema=config["schema"],
        authenticator="SNOWFLAKE_JWT",
        private_key_file=str(private_key_path),
        private_key_file_pwd=passphrase,
        login_timeout=30,
    )

    return connection
