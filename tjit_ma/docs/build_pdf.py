"""Rebuild Algorithm_Guide.pdf from Algorithm_Guide.html with headless Microsoft Edge (or Chrome).

    python docs/build_pdf.py

The HTML loads KaTeX (formulas) and Mermaid (flowcharts) from a CDN, so an internet connection is
needed; the browser is given time to render both before printing."""
import os
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "Algorithm_Guide.html")
OUT = os.path.join(HERE, "Algorithm_Guide.pdf")
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            shutil.which("msedge") or "", shutil.which("google-chrome") or "", shutil.which("chromium") or ""]


def main():
    browser = next((b for b in BROWSERS if b and os.path.exists(b)), None)
    if browser is None:
        raise SystemExit("no Edge/Chrome found: open Algorithm_Guide.html in a browser and print it to PDF")
    url = "file:///" + SRC.replace("\\", "/")
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--virtual-time-budget=30000",
                    "--no-pdf-header-footer", f"--print-to-pdf={OUT}", url],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
