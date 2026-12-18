"""Oral Insight as a double-click program: a small window that runs the server and opens the page.

The window and the server are two processes. The window stays quick while the models load, can say what went
wrong if the server fails, and takes the server with it when it closes: the server holds a connection to the
window and stops as soon as that connection ends, however the window went away.

    launcher.py                    the window
    launcher.py --no-window        the same in a terminal (also used when there is no screen)
    launcher.py --port 8020        another port
"""
import argparse
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from pathlib import Path

APP = Path(__file__).resolve().parent
PORT = 8000
WINDOWS = os.name == "nt"
TEAL, DARK, GREY = "#0F6B66", "#072B2D", "#526466"


# ------------------------------------------------------------------ the server process
def serve(port: int, window_port: int):
    """Run the server until the window closes."""
    window = socket.create_connection(("127.0.0.1", window_port), timeout=30)
    window.settimeout(None)

    def wait_for_the_end():
        try:
            window.recv(1)
        except OSError:
            pass
        os._exit(0)

    threading.Thread(target=wait_for_the_end, daemon=True).start()
    sys.path.insert(0, str(APP / "web"))
    import uvicorn
    import server
    uvicorn.run(server.app, host="127.0.0.1", port=port, log_level="warning")


# ------------------------------------------------------------------ starting and watching it
def is_running(port: int) -> bool:
    import json
    import urllib.request
    # no proxy: some school and office computers send even local addresses to one
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/api/health", timeout=2) as answer:
            return json.load(answer).get("status") == "ok"
    except (OSError, ValueError, AttributeError):
        return False


def free_port(first: int) -> int:
    for port in range(first, first + 50):
        with socket.socket() as test:
            if not WINDOWS:
                test.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                test.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise OSError("no free port")


def open_log():
    """The log lies beside the program, or in the temporary folder when that is not writable (e.g. a CD)."""
    for folder in (APP.parent, Path(tempfile.gettempdir())):
        try:
            path = folder / "oral_insight_log.txt"
            return path, open(path, "w", encoding="utf-8", errors="replace")
        except OSError:
            continue
    return None, subprocess.DEVNULL


class Server:
    def __init__(self, port: int):
        self.port = free_port(port)
        self.url = f"http://localhost:{self.port}"
        self.log_path, log = open_log()
        self.link = socket.create_server(("127.0.0.1", 0))      # the connection the server process holds on to
        python = Path(sys.executable)
        if WINDOWS:
            python = python.with_name("python.exe")
        environment = dict(os.environ, YOLO_AUTOINSTALL="false")   # never install anything by itself
        self.process = subprocess.Popen(
            [str(python), "-E", "-s", "-u", "-X", "utf8", "-W", "ignore", str(APP / "launcher.py"), "--serve", str(self.link.getsockname()[1]), "--port", str(self.port)],
            cwd=APP, env=environment, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if WINDOWS else 0,
        )
        self.connections = []
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        try:
            self.connections.append(self.link.accept()[0])
        except OSError:
            pass

    def state(self) -> str:
        if self.process.poll() is not None:
            return "stopped"
        return "ready" if is_running(self.port) else "starting"

    def last_lines(self) -> str:
        try:
            lines = self.log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        except (OSError, AttributeError):
            return ""
        return "\n".join(lines[-4:])

    def stop(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(5)
            except subprocess.TimeoutExpired:
                self.process.kill()


# ------------------------------------------------------------------ the window
def window(port: int):
    import tkinter as tk
    from tkinter import font

    if WINDOWS:                      # sharp text on screens with scaling (125 %, 150 % ...)
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    root = tk.Tk()
    root.title("Oral Insight")
    root.resizable(False, False)
    root.configure(bg="white")
    try:
        root.iconphoto(True, tk.PhotoImage(file=str(APP / "icon.png")))
    except tk.TclError:
        pass
    family = "Segoe UI" if WINDOWS else next((f for f in ("Noto Sans", "Cantarell", "DejaVu Sans") if f in font.families()), "Helvetica")

    pictures = {}

    def picture(parent, name, colour):
        try:
            pictures[name] = tk.PhotoImage(file=str(APP / name))            # kept, or tkinter forgets the picture
            return tk.Label(parent, image=pictures[name], bg=colour, borderwidth=0)
        except tk.TclError:
            return tk.Label(parent, bg=colour)

    head = tk.Frame(root, bg=DARK, padx=22, pady=16)
    head.pack(fill="x")
    picture(head, "window_logo.png", DARK).pack(side="left", padx=(0, 16))
    words = tk.Frame(head, bg=DARK)
    words.pack(side="left")
    tk.Label(words, text="Oral Insight", bg=DARK, fg="white", font=(family, 20, "bold")).pack(anchor="w")
    tk.Label(words, text="From one photo to a treatment plan", bg=DARK, fg="#B5D3D0", font=(family, 11)).pack(anchor="w")
    body = tk.Frame(root, bg="white", padx=22, pady=16)
    body.pack(fill="both")
    status = tk.Label(body, bg="white", fg="#0F172A", font=(family, 12, "bold"), anchor="w", justify="left", width=40)
    status.pack(fill="x")
    detail = tk.Label(body, bg="white", fg=GREY, font=(family, 10), anchor="w", justify="left", wraplength="300p")
    detail.pack(fill="x", pady=(4, 14))
    buttons = tk.Frame(body, bg="white")
    buttons.pack(fill="x")
    style = dict(font=(family, 11, "bold"), relief="flat", borderwidth=0, padx=18, pady=8, cursor="hand2")
    open_button = tk.Button(buttons, text="Open page", bg=TEAL, fg="white", activebackground="#0B5F58", activeforeground="white",
                            disabledforeground="#94A3B8", **style)
    open_button.pack(side="left")
    tk.Button(buttons, text="Stop", bg="#E2E8F0", fg="#1F2937", activebackground="#CBD5E1", command=root.destroy, **style).pack(side="left", padx=10)

    credit = tk.Frame(body, bg="white")
    credit.pack(fill="x", pady=(20, 0))
    tk.Frame(credit, bg="#DCE5E4", height=1).pack(fill="x", pady=(0, 14))
    picture(credit, "university_logo.png", "white").pack(side="left", padx=(0, 14))
    tk.Label(credit, text="Project prepared by\nFaizan Danish", bg="white", fg="#12292B", font=(family, 10, "bold"), justify="left").pack(side="left")

    server = Server(port)
    open_button.configure(command=lambda: webbrowser.open(server.url))
    started, answers = time.time(), []

    def ask():                       # in a thread, so that waiting for an answer never freezes the window
        answers.append(server.state())

    def show(ready: bool, title: str, text: str):
        status.configure(text=title)
        detail.configure(text=text)
        open_button.configure(state="normal" if ready else "disabled", bg=TEAL if ready else "#E2E8F0")

    def watch(before="starting"):
        state = answers.pop() if answers else before
        if state == "stopped":
            show(False, "Oral Insight could not start", f"{server.last_lines()}\n\nDetails: {server.log_path}")
            return
        if state == "ready" and before != "ready":
            show(True, "Oral Insight is running", f"{server.url}\nKeep this window open while you work. Closing it stops the app.")
            webbrowser.open(server.url)
        elif state == "starting" and before != "ready":
            seconds = int(time.time() - started)
            slow = "\nThe first start takes longer, up to a few minutes on a slow computer." if seconds > 12 else ""
            show(False, f"Loading the AI models ... {seconds} s", "The page opens in your browser when they are ready." + slow)
        if state != "ready" or before != "ready":
            threading.Thread(target=ask, daemon=True).start()
        elif server.process.poll() is not None:
            answers.append("stopped")
        root.after(1000, watch, "ready" if "ready" in (state, before) else state)

    watch()
    root.update_idletasks()
    x, y = (root.winfo_screenwidth() - root.winfo_width()) // 2, (root.winfo_screenheight() - root.winfo_height()) // 3
    root.geometry(f"+{max(0, x)}+{max(0, y)}")
    try:
        root.mainloop()
    finally:
        server.stop()


def terminal(port: int):
    server = Server(port)
    print("Loading the AI models ...", flush=True)
    try:
        while (state := server.state()) == "starting":
            time.sleep(1)
        if state == "stopped":
            sys.exit(f"Oral Insight could not start:\n{server.last_lines()}")
        print(f"Oral Insight is running on {server.url}  (Ctrl+C stops it)", flush=True)
        webbrowser.open(server.url)
        server.process.wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--serve", type=int, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.serve:
        return serve(options.port, options.serve)
    if is_running(options.port):             # started twice: show the page of the one that runs
        webbrowser.open(f"http://localhost:{options.port}")
        return None
    if options.no_window or not (WINDOWS or os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return terminal(options.port)
    return window(options.port)


if __name__ == "__main__":
    main()
