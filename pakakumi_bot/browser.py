import time
import re
import logging
from playwright.sync_api import sync_playwright

import config

logger = logging.getLogger(__name__)


class BrowserManager:
    def __init__(self, phone: str, password: str, headless: bool = False):
        self.phone = phone
        self.password = password
        self.headless = headless
        self.playwright = None
        self.browser = None
        self.page = None
        self.context = None
        self.ws_connections = []
        self._ws_handler = None

    def __enter__(self):
        self.playwright = sync_playwright().start()
        self.browser = self.playwright.chromium.launch(
            headless=self.headless,
            args=[
                "--disable-web-security",
                "--no-sandbox",
                "--disable-blink-features=AutomationControlled",
                "--disable-features=IsolateOrigins,site-per-process",
            ],
        )
        self.context = self.browser.new_context(
            viewport={"width": 1280, "height": 720},
            locale="en-US",
            timezone_id="Africa/Nairobi",
            user_agent=(
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            ),
        )
        self.page = self.context.new_page()
        self.page.add_init_script("""
            Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
            Object.defineProperty(navigator, 'plugins', { get: () => [1,2,3] });
        """)
        self._setup_ws_interception()
        logger.info("Browser launched (headless=%s)", self.headless)
        return self

    def __exit__(self, *args):
        self.close()

    def _setup_ws_interception(self):
        def on_ws(ws):
            self.ws_connections.append(ws)
            ws.on("framesent", lambda f: self._handle_frame(f, "sent"))
            ws.on("framereceived", lambda f: self._handle_frame(f, "recv"))

        self.page.on("websocket", on_ws)

    def _handle_frame(self, frame, direction):
        try:
            payload = frame.text
        except AttributeError:
            return
        except Exception as exc:
            logger.warning("WS frame error: %s", exc)
            return
        if payload and self._ws_handler:
            self._ws_handler(payload)

    def set_ws_handler(self, handler):
        self._ws_handler = handler

    def navigate(self):
        self.page.goto(config.URL, wait_until="domcontentloaded")
        self.page.wait_for_timeout(3000)

    def login(self):
        try:
            resp = self.page.request.post(
                "https://api.pakakumi.com/auth/login",
                data={"phone": f"+254{self.phone[-9:]}", "password": self.password},
            )
            if resp.status == 200:
                logger.info("API login OK — %s", resp.json().get("username", "?"))
            else:
                logger.warning("API login status=%s body=%s", resp.status, resp.text()[:200])

            self.page.goto(config.URL, wait_until="domcontentloaded")
            self.page.wait_for_timeout(5000)
            self._dismiss_popups()
            logger.info("Login flow complete")

        except Exception as e:
            logger.error("Login error: %s", e)

    def _dismiss_popups(self):
        for _ in range(3):
            try:
                close_sel = config.SELECTORS["close_popup"]
                close_btns = self.page.locator(close_sel)
                if close_btns.count() > 0:
                    close_btns.first.click()
                    self.page.wait_for_timeout(1000)
                    logger.info("Dismissed popup")
                    continue
            except Exception as exc:
                logger.warning("Popup dismiss error: %s", exc)
            try:
                self.page.mouse.click(10, 10)
                self.page.wait_for_timeout(1000)
            except Exception as exc:
                logger.warning("Mouse click error: %s", exc)
            break

    def close(self):
        try:
            if self.context:
                self.context.close()
            if self.browser:
                self.browser.close()
            if self.playwright:
                self.playwright.stop()
            logger.info("Browser closed")
        except Exception as exc:
            logger.warning("Close error: %s", exc)
