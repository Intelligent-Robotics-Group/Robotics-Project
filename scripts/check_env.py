import os
import sys


def check_env():
    print("=== Environment Check Started ===")
    print(f"OS: {sys.platform}")
    if sys.prefix == sys.base_prefix:
        print("⚠️ WARNING: Not running in a virtual environment. Strongly recommend using `uv run`.")
    else:
        print(f"✅ Python virtual environment OK: {sys.prefix}")
    
    webots_home = os.environ.get("WEBOTS_HOME")
    if not webots_home:
        if sys.platform == 'darwin':
            guess = "/Applications/Webots.app"
        elif sys.platform.startswith('win'):
            guess = "C:\\Program Files\\Webots"
        else:
            guess = "/usr/local/webots"
        if os.path.exists(guess):
            print(f"✅ Found default Webots path: {guess}")
        else:
            print("❌ Webots not found. Please set the `WEBOTS_HOME` environment variable.")
    else:
        print(f"✅ WEBOTS_HOME is set to: {webots_home}")
    print("=== Environment Check Ended ===")

if __name__ == "__main__":
    check_env()
