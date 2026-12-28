"""Capture actual Streamlit UI backed by the local synthetic fixture API."""
from pathlib import Path
from playwright.sync_api import sync_playwright

out = Path("demo-capture")
out.mkdir(exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    context = browser.new_context(viewport={"width": 1200, "height": 900},
                                  record_video_dir=str(out), record_video_size={"width": 1200, "height": 900})
    page = context.new_page()
    page.goto("http://127.0.0.1:8501", wait_until="domcontentloaded")
    page.get_by_text("API online", exact=False).wait_for(timeout=60000)
    page.get_by_role("textbox", name="Your question").fill("What does spectral radius control?")
    page.get_by_role("button", name="Ask", exact=True).click()
    page.get_by_text("Citations", exact=True).wait_for(timeout=30000)
    page.screenshot(path=str(out / "01-cited-answer.png"), full_page=True)
    page.wait_for_timeout(2000)
    page.get_by_role("tab", name="Research a new topic", exact=False).click()
    page.get_by_role("textbox", name="Topic", exact=True).fill("reservoir computing memory")
    page.get_by_role("button", name="Research topic").click()
    page.get_by_text("Circuit open: demo-unavailable; continue with other sources.", exact=True).wait_for(timeout=60000)
    page.screenshot(path=str(out / "02-recovery.png"), full_page=True)
    page.wait_for_timeout(2500)
    video = page.video
    context.close()
    video.save_as(str(out / "demo.webm"))
    original = Path(video.path())
    if original != out / "demo.webm":
        original.unlink(missing_ok=True)
    browser.close()
