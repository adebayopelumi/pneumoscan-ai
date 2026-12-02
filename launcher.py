"""Open PneumoScan in a native macOS window (pywebview) instead of a browser tab.

The launcher starts the Streamlit server as a child process on a free port, shows it
in a window, and stops the server when the window goes away. It never touches other
apps: if port 8501 is taken, it picks another port.
"""
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(BASE_DIR, "app", "streamlit_app.py")
PREFERRED_PORT = 8501


def free_port(preferred=PREFERRED_PORT):
    """Return the preferred port if nothing is using it, otherwise one the OS picks."""
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("", port))
            except OSError:
                continue
            return s.getsockname()[1]
    raise RuntimeError("No free port available")


def serve(port, parent_pid):
    """Child process: run Streamlit, and exit as soon as the launcher has gone.

    Polling the parent covers every way the window can close (window closed, Cmd+Q,
    a crash or a kill), so the server never lingers in the background.
    """
    def exit_with_parent():
        while os.getppid() == parent_pid:
            time.sleep(1)
        os._exit(0)

    threading.Thread(target=exit_with_parent, daemon=True).start()
    os.chdir(BASE_DIR)
    from streamlit.web import cli
    sys.argv = [
        "streamlit", "run", APP,
        "--server.headless", "true",
        "--server.port", str(port),
        "--browser.gatherUsageStats", "false",
        "--server.enableCORS", "false",
        "--server.enableXsrfProtection", "false",
    ]
    sys.exit(cli.main())


def wait_for_server(port, server, timeout=60):
    """Wait until Streamlit answers its health check, or give up if it exits."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if server.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://localhost:{port}/_stcore/health", timeout=1):
                return True
        except Exception:
            time.sleep(0.3)
    return False


def main():
    import webview

    port = free_port()
    server = subprocess.Popen(
        [sys.executable, os.path.abspath(__file__), "--serve", str(port), str(os.getpid())]
    )
    try:
        if not wait_for_server(port, server):
            print("Streamlit failed to start.", file=sys.stderr)
            sys.exit(1)
        print(f"PneumoScan is running at http://localhost:{port}", flush=True)

        webview.create_window(
            title="PneumoScan",
            url=f"http://localhost:{port}",
            width=1280,
            height=820,
            min_size=(900, 650),
            text_select=True,
        )
        webview.start(gui="cocoa")
    finally:
        server.terminate()


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--serve":
        serve(int(sys.argv[2]), int(sys.argv[3]))
    else:
        main()
