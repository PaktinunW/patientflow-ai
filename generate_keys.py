from pathlib import Path
from getpass import getpass
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

key_dir = Path.home() / ".snowflake"
key_dir.mkdir(exist_ok=True)

private_path = key_dir / "patientflow_key.p8"
public_path = key_dir / "patientflow_key.pub"

if private_path.exists() or public_path.exists():
    raise FileExistsError("Key files already exist.")

password = getpass("Create a key passphrase: ").encode()

private_key = rsa.generate_private_key(
    public_exponent=65537,
    key_size=2048
)

private_path.write_bytes(
    private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.BestAvailableEncryption(password)
    )
)

public_path.write_bytes(
    private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo
    )
)

print("RSA keys generated successfully.")
print("Private key:", private_path)
print("Public key:", public_path)