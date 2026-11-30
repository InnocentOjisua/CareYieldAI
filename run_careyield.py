"""Start the CareYield API and the Streamlit app together.

    python run_careyield.py

Stops both when you press Ctrl+C. To run them yourself instead:
    uvicorn careyield_agent:app --port 8000
    streamlit run streamlit_app.py
"""
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
API_PORT = os.getenv("CAREYIELD_API_PORT", "8000")
os.environ.setdefault("CAREYIELD_API_URL", f"http://127.0.0.1:{API_PORT}/api/v1")


def wait_for_api(url, seconds=60):
    for _ in range(seconds * 2):
        try:
            urllib.request.urlopen(url + "/health", timeout=2)
            return True
        except Exception:
            time.sleep(0.5)
    return False


def main():
    api = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "careyield_agent:app",
         "--port", API_PORT], cwd=HERE)
    try:
        if not wait_for_api(os.environ["CAREYIELD_API_URL"]):
            print("The API did not start. Check the messages above.")
            return 1
        print(f"API ready at {os.environ['CAREYIELD_API_URL']}")
        return subprocess.call(
            [sys.executable, "-m", "streamlit", "run", "streamlit_app.py"],
            cwd=HERE)
    except KeyboardInterrupt:
        return 0
    finally:
        api.terminate()


if __name__ == "__main__":
    sys.exit(main())
