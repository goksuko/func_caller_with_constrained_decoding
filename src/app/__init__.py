from .env_check import enter_with_env_check


def main() -> None:
    print("Hello from func-caller-with-constrained-decoding!")
    enter_with_env_check()  # uv run already sets up the environment, no needed
