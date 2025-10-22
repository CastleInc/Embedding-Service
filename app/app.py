if __name__ == "__main__":
    import uvicorn
    import os
    import sys
    from dotenv import load_dotenv
    from pathlib import Path

    # Add parent directory to Python path
    parent_dir = Path(__file__).resolve().parent.parent
    if str(parent_dir) not in sys.path:
        sys.path.insert(0, str(parent_dir))

    # Load base .env
    load_dotenv()

    # Ensure VAULT_PATH is set
    vault_path_env = os.getenv("VAULT_PATH")
    if not vault_path_env:
        print("Error: VAULT_PATH environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    dotenv_path = Path(vault_path_env)
    print(f"Loading environment variables from: {dotenv_path}")
    load_dotenv(dotenv_path=dotenv_path)

    uvicorn.run(
        "app.api:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT")),
        # ssl_keyfile=os.getenv("SSL_KEYFILE"),
        # ssl_certfile=os.getenv("SSL_CERTFILE"),
    )
