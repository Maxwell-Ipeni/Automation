import re
import json
import time
import logging
from collections import deque

import config

P = lambda *a, **k: print(*a, **k, flush=True)


def diagnose_dom(page):
    html = page.content()
    P("\n" + "=" * 60)
    P("  DOM DIAGNOSTIC — page structure dump")
    P("=" * 60)
    targets = ["KES", "Bet", "Cash", "crash", "bust", "Login", "Submit",
               "phone", "password", "nonce", "seed", "input", "button",
               "place bet", "cash out"]
    for t in targets:
        matches = list(re.finditer(
            r'<[^>]*{}[^>]*>'.format(re.escape(t)), html, re.IGNORECASE
        ))
        for m in matches[:3]:
            ctx = html[max(0, m.start()-80):m.end()+80]
            P(f"[DOM:{t}] {ctx}")
    P("=" * 60)
    all_text = page.locator("body").text_content() or ""
    P(f"[DOM] Body text (first 3000 chars):\n{all_text[:3000]}")
    P("=" * 60 + "\n")

logger = logging.getLogger(__name__)


class WsLogRecord:
    def __init__(self, msg_type: str, payload: str, latency_ms: float):
        self.msg_type = msg_type
        self.payload = payload
        self.latency_ms = round(latency_ms, 1)
        self.timestamp = time.time()


class RoundMetrics:
    def __init__(self):
        self.reset()

    def reset(self):
        self.start_time = None
        self.first_profit_time = None
        self.last_event_time = None
        self.tick_deltas = []
        self.cashout_count = 0
        self.profit_count = 0
        self.max_multiplier = 0.0
        self.final_crash = 0.0
        self.round_duration_ms = 0.0
        self.has_ticks = False
        self.has_crash = False


class GameMonitor:
    def __init__(self, page):
        self.page = page
        self.current_multiplier = 0.0
        self.latest_crash = 0.0
        self.balance = 0.0
        self.round_active = False
        self.round_id = 0
        self.revealed_seeds = {}

        self.metrics = RoundMetrics()
        self._last_tick_time = None
        self._last_ws_time = None

        self.on_crash_callbacks = []
        self.on_tick_callbacks = []
        self.on_round_start_callbacks = []
        self.on_ws_message_callbacks = []

        self.ws_log = deque(maxlen=500)
        self.ws_latencies = deque(maxlen=100)
        self.ws_message_count = 0
        self.ws_error_count = 0
        self.last_ws_activity = time.time()
        self.ws_reconnect_attempts = 0

    def on_crash(self, callback):
        self.on_crash_callbacks.append(callback)

    def on_tick(self, callback):
        self.on_tick_callbacks.append(callback)

    def on_round_start(self, callback):
        self.on_round_start_callbacks.append(callback)

    def on_ws_message(self, callback):
        self.on_ws_message_callbacks.append(callback)

    def _compute_latency(self) -> float:
        now = time.time() * 1000
        if self._last_ws_time is not None:
            return now - self._last_ws_time
        return 0.0

    def handle_ws_message(self, payload: str):
        self.ws_message_count += 1
        now = time.time() * 1000
        latency = self._compute_latency()
        self.ws_latencies.append(latency)
        self._last_ws_time = now
        self.last_ws_activity = time.time()

        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            self.ws_error_count += 1
            return
        msg_type = data.get("type", "")

        record = WsLogRecord(msg_type, payload[:200], latency)
        self.ws_log.append(record)

        if self.ws_message_count <= 30:
            keys = list(data.keys())
            sample = {k: str(data[k])[:80] for k in keys[:4]}
            P(f"[WS#{self.ws_message_count}] type={msg_type!r} keys={keys} sample={sample}")

        if msg_type in ("tick", "profit", "multiplier"):
            mult = data.get("multiplier") or data.get("value") or data.get("m")
            if mult:
                mult = float(mult)
                if self._last_tick_time is not None:
                    delta = now - self._last_tick_time
                    self.metrics.tick_deltas.append(delta)
                self._last_tick_time = now
                self.metrics.last_event_time = now
                self.metrics.profit_count += 1
                self.metrics.has_ticks = True
                if self.metrics.first_profit_time is None:
                    self.metrics.first_profit_time = now
                if mult > self.current_multiplier:
                    self.current_multiplier = mult
                if mult > self.metrics.max_multiplier:
                    self.metrics.max_multiplier = mult
                for cb in self.on_tick_callbacks:
                    cb(mult)

        elif msg_type in ("crash", "bust", "game_over"):
            mult = (data.get("multiplier") or data.get("value")
                    or data.get("crashPoint") or data.get("point"))
            if mult:
                self.latest_crash = float(mult)
                self.metrics.final_crash = float(mult)
            self.metrics.has_crash = True
            if self.metrics.start_time and self._last_tick_time:
                self.metrics.round_duration_ms = self._last_tick_time - self.metrics.start_time
            self.round_active = False
            self.current_multiplier = 0.0
            self._last_tick_time = None
            for cb in self.on_crash_callbacks:
                cb(self.latest_crash)
            self.metrics.reset()

        elif msg_type in ("cashout", "cash_out"):
            mult = data.get("multiplier") or data.get("value") or data.get("at")
            if mult:
                self.metrics.cashout_count += 1

        elif msg_type in ("round_start", "start", "new_round"):
            self.round_active = True
            self.current_multiplier = 1.0
            self._last_tick_time = None
            self.metrics.start_time = now
            self.metrics.reset()
            self.round_id += 1
            for cb in self.on_round_start_callbacks:
                cb(self.round_id)

        elif msg_type == "balance":
            bal = data.get("balance") or data.get("amount") or data.get("value")
            if bal:
                self.balance = float(bal)

        for cb in self.on_ws_message_callbacks:
            cb(msg_type, data)

    def check_ws_health(self) -> bool:
        idle_seconds = time.time() - self.last_ws_activity
        if idle_seconds > 30:
            self.ws_reconnect_attempts += 1
            logger.warning(f"WS idle for {idle_seconds:.0f}s (attempt {self.ws_reconnect_attempts})")
            return False
        return True

    def avg_ws_latency(self) -> float:
        if not self.ws_latencies:
            return 0.0
        return sum(self.ws_latencies) / len(self.ws_latencies)

    def scrape_revealed_seeds(self) -> dict:
        result = {"server_seed": None, "client_seed": None, "nonce": 0}
        try:
            page_text = self.page.locator("body").text_content() or ""
            ss = re.search(r'server\s*seed[:\s]+([a-f0-9]{64})', page_text, re.IGNORECASE)
            if ss:
                result["server_seed"] = ss.group(1)
            cs = re.search(r'client\s*seed[:\s]+(\S+)', page_text, re.IGNORECASE)
            if cs:
                result["client_seed"] = cs.group(1).strip()
            nc = re.search(r'nonce[:\s]+(\d+)', page_text, re.IGNORECASE)
            if nc:
                result["nonce"] = int(nc.group(1))
        except Exception as exc:
            logger.warning("Seed scrape error: %s", exc)
        self.revealed_seeds = result
        return result

    def get_tick_deltas(self) -> list:
        return self.metrics.tick_deltas[-20:] if self.metrics.tick_deltas else []

    def get_first_profit_delta_ms(self) -> float:
        if self.metrics.first_profit_time and self.metrics.start_time:
            return self.metrics.first_profit_time - self.metrics.start_time
        return float("inf")

    def has_dead_air(self) -> bool:
        if self.round_active and self.metrics.start_time:
            elapsed = (time.time() * 1000) - self.metrics.start_time
            return elapsed > 200 and not self.metrics.has_ticks
        return False

    def get_balance_from_dom(self) -> float:
        try:
            el = self.page.locator(config.SELECTORS["balance_element"]).first
            if el.count() == 0:
                el = self.page.locator("text=/KES\\s*[\\d,]+(\\.[\\d]+)?/").first
            if el.count() > 0:
                text = el.text_content() or ""
                nums = re.findall(r"[\d,]+(?:\.\d+)?", text)
                if nums:
                    return float(nums[0].replace(",", ""))
        except Exception as exc:
            logger.warning("Balance scrape error: %s", exc)
        return 0.0

    def scrape_latest_crash(self) -> float:
        try:
            html = self.page.content()
            nums = re.findall(r'(\d+\.\d+)\s*x', html, re.IGNORECASE)
            if nums:
                return float(nums[-1])
        except Exception as exc:
            logger.warning("Crash scrape error: %s", exc)
        return 0.0

    def preload_crash_history(self) -> list:
        nums = []
        try:
            body = (self.page.locator("body").text_content() or "")
            nums = re.findall(r'(\d+\.\d+)\s*x', body, re.IGNORECASE)
            nums = [float(n) for n in nums if float(n) > 0]
        except Exception as exc:
            logger.warning("Preload crash history error: %s", exc)
        return nums[-60:] if nums else []

    def is_betting_open(self) -> bool:
        try:
            btn = self.page.locator(config.SELECTORS["bet_button"]).first
            if btn.count() > 0:
                return btn.is_enabled()
        except Exception as exc:
            logger.warning("is_betting_open error: %s", exc)
        return False

    def place_bet(self, amount: float, auto_cashout: float) -> bool:
        try:
            amt = str(int(amount))
            target = f"{auto_cashout:.2f}"
            result = self.page.evaluate(f"""
                () => {{
                    const inputs = Array.from(document.querySelectorAll('input')).filter(
                        el => el.offsetParent !== null && el.type !== 'hidden'
                    );
                    if (!inputs.length) return 'no_inputs';
                    const fire = (el, val) => {{
                        const nativeInputValueSetter = Object.getOwnPropertyDescriptor(
                            window.HTMLInputElement.prototype, 'value'
                        ).set;
                        nativeInputValueSetter.call(el, val);
                        el.dispatchEvent(new Event('input', {{bubbles:true}}));
                        el.dispatchEvent(new Event('change', {{bubbles:true}}));
                    }};
                    fire(inputs[0], '{amt}');
                    if (inputs.length > 1) fire(inputs[1], '{target}');
                    const btns = document.querySelectorAll('button');
                    for (const b of btns) {{
                        if (b.textContent.trim().includes('Bet')) {{
                            b.click();
                            return 'ok';
                        }}
                    }}
                    return 'no_btn';
                }}
            """)
            if result == 'ok':
                logger.info("Bet placed: KES %d @ %.2fx", int(amount), auto_cashout)
                return True
            logger.warning("place_bet: result=%s", result)
        except Exception as exc:
            logger.error("place_bet error: %s", exc)
        return False


