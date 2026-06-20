import time
import re
import logging

try:
    import msgpack
except ImportError:
    msgpack = None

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
                "--disable-dev-shm-usage",
                "--disable-gpu",
                "--disable-software-rasterizer",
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
            
            // JS-level WS interception as fallback
            window.__ws_log = [];
            const _origWS = window.WebSocket;
            window.WebSocket = function(url, protocols) {
                const ws = new _origWS(url, protocols);
                ws.addEventListener('message', function(e) {
                    try {
                        let data = e.data;
                        if (data instanceof ArrayBuffer) data = new Uint8Array(data);
                        if (data instanceof Uint8Array) {
                            let arr = [];
                            for (let i = 0; i < data.length; i++) arr.push(data[i]);
                            window.__ws_log.push({t: Date.now(), d: arr, b: true});
                        } else {
                            window.__ws_log.push({t: Date.now(), d: data, b: false});
                        }
                        if (window.__ws_log.length > 200) window.__ws_log.shift();
                    } catch(err) {}
                });
                return ws;
            };
            window.WebSocket.prototype = _origWS.prototype;
            window.WebSocket.CONNECTING = _origWS.CONNECTING;
            window.WebSocket.OPEN = _origWS.OPEN;
            window.WebSocket.CLOSING = _origWS.CLOSING;
            window.WebSocket.CLOSED = _origWS.CLOSED;
        """)
        self._setup_ws_interception()
        logger.info("Browser launched (headless=%s)", self.headless)
        return self

    def __exit__(self, *args):
        self.close()

    def _setup_ws_interception(self):
        self._ws_active_connections = []

        def on_ws(ws):
            logger.info("WebSocket OPEN: %s", ws.url)
            ws._is_active = True
            self._ws_active_connections.append(ws)
            # Mark old connections as inactive (only latest matters)
            while len(self._ws_active_connections) > 1:
                old_ws = self._ws_active_connections.pop(0)
                old_ws._is_active = False
                logger.info("Deactivated old WS connection: %s", old_ws.url)

            def handle_all(event_name, f):
                if not getattr(ws, '_is_active', True):
                    return
                try:
                    # In Playwright 1.60+, frame IS the raw bytes directly
                    data = f if isinstance(f, bytes) else (f.encode('utf-8') if isinstance(f, str) else b'')
                    if not data:
                        logger.debug("WS %s: empty frame", event_name)
                        return

                    # Log raw frame info for debugging
                    logger.debug("WS %s raw bytes: len=%d first_hex=%s", event_name, len(data), data[:20].hex())

                    # Try MessagePack decode first, then JSON, then raw bytes
                    payload = None
                    if msgpack:
                        try:
                            decoded = msgpack.unpackb(data, raw=False)
                            if decoded:
                                import json
                                payload = json.dumps(decoded)
                                logger.info("WS %s msgpack: %s", event_name, payload[:300])
                        except Exception as e:
                            try:
                                payload = data.decode('utf-8', errors='replace')
                                if payload.strip():
                                    logger.info("WS %s utf8: %s", event_name, payload[:300])
                            except:
                                logger.debug("WS %s: could not decode", event_name)
                    else:
                        payload = data.decode('utf-8', errors='replace')

                    if self._ws_handler and payload:
                        self._ws_handler(payload)
                except Exception as exc:
                    logger.warning("WS handle error (%s): %s", event_name, exc)

            ws.on("framesent", lambda f: handle_all("sent", f))
            ws.on("framereceived", lambda f: handle_all("recv", f))
            ws.on("close", lambda: logger.info("WebSocket CLOSED: %s", ws.url))
            ws.on("socketerror", lambda e: logger.warning("WebSocket ERROR: %s", e))

        self.page.on("websocket", on_ws)

    def _handle_frame(self, frame, direction):
        try:
            payload = getattr(frame, 'text', None) or getattr(frame, 'payload', None) or ''
            if not payload:
                return
            if isinstance(payload, bytes):
                payload = payload.decode('utf-8', errors='replace')
        except Exception as exc:
            logger.warning("WS frame parse error: %s", exc)
            return
        if payload and self._ws_handler:
            self._ws_handler(payload)

    def set_ws_handler(self, handler):
        self._ws_handler = handler

    def navigate(self):
        self.page.goto(config.URL, wait_until="domcontentloaded")
        self.page.wait_for_timeout(3000)

    def poll_js_ws(self) -> list:
        try:
            msgs = self.page.evaluate("() => { const m = window.__ws_log || []; window.__ws_log = []; return m; }")
            return msgs or []
        except Exception as e:
            logger.debug("poll_js_ws error: %s", e)
            return []

    def login(self):
        try:
            resp = self.page.request.post(
                "https://api.pakakumi.com/auth/login",
                data={"phone": f"+254{self.phone[-9:]}", "password": self.password},
            )
            if resp.status != 200:
                logger.error("Login failed: status=%s %s", resp.status, resp.text()[:200])
                return False

            logger.info("API login OK — %s", resp.json().get("username", "?"))
            self._dismiss_popups()
            logger.info("Login flow complete — reloading page to re-establish WS")
            ws_count_before = len(self.ws_connections)
            self.page.reload(wait_until="domcontentloaded")
            self.page.wait_for_timeout(5000)
            logger.info("After reload: WS connections before=%d, after=%d",
                        ws_count_before, len(self.ws_connections))
            self._dismiss_popups()
            return True

        except Exception as e:
            logger.error("Login error: %s", e)
            return False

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
