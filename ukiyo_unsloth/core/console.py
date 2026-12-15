"""What the tool says and asks. Tests replace this with a scripted one."""
import sys
import time
import webbrowser


class Console:
    interactive = True

    def __init__(self):
        self.interactive = sys.stdin.isatty()

    def say(self, text=""):
        try:
            print(text, flush=True)
        except (OSError, ValueError):
            pass                        # the terminal went away; the work, and above all a stop, carries on

    def ask(self, prompt):
        """One line from the keyboard. Empty when there is no keyboard."""
        try:
            return input(prompt).strip()
        except EOFError:
            return ""

    def confirm(self, prompt, default=True):
        answer = self.ask(f"{prompt} [{'Y/n' if default else 'y/N'}] ").lower()
        return default if not answer else answer in ("y", "yes")

    def open(self, url):
        try:
            return webbrowser.open(url)
        except Exception:
            return False

    def sleep(self, seconds):
        time.sleep(seconds)
