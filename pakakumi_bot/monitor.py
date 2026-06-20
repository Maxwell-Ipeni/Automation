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
        self.first_profit_delta_ms = 0.0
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

        # Handle both list-format [type, data] and dict-format {"type": type, ...}
        # For list-format, data can be dict {"key": value} or a raw numeric value (e.g., elapsed time)
        if isinstance(data, list) and len(data) >= 2:
            msg_type = str(data[0]) if isinstance(data[0], (str, int)) else ""
            # Preserve raw value for numeric channels
            if isinstance(data[1], dict):
                msg_data = data[1]
            else:
                msg_data = {"_raw_value": data[1]}  # Preserve raw value for numeric channels
            msg_value = data[1] if len(data) > 1 else None  # Keep raw value accessible
        elif isinstance(data, dict):
            msg_type = data.get("type", "")
            msg_data = data
            msg_value = None
        else:
            msg_type = ""
            msg_data = {}
            msg_value = None

        record = WsLogRecord(msg_type, payload[:200], latency)
        self.ws_log.append(record)

        if self.ws_message_count <= 30:
            P(f"[WS#{self.ws_message_count}] type={msg_type!r} data_keys={list(msg_data.keys())[:4]}")

        if msg_type in ("tick", "profit", "multiplier") or msg_type == "1503":
            # 1503 = tick/multiplier channel
            # msg_data may be dict with multiplier OR msg_value contains raw numeric (elapsed time ms)
            mult = None
            if isinstance(msg_data, dict) and "_raw_value" not in msg_data:
                mult = msg_data.get("multiplier") or msg_data.get("value") or msg_data.get("m")
            elif msg_value is not None and isinstance(msg_value, (int, float)):
                # For 1503 numeric value - could be elapsed time, not multiplier
                # Only treat as multiplier if value <= 1000 (actual multiplier range)
                if msg_value <= 1000:
                    mult = msg_value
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

        logger.info(f"[MONITOR] handle_ws_message called: type={msg_type!r}, has_crash_callbacks={len(self.on_crash_callbacks)}")
        if msg_type in ("crash", "bust", "game_over", "game_crash", "1504"):
            # 1504 = crash event channel: ["1504", {"gameCrash": x.xx, ...}]
            logger.info(f"[MONITOR] 1504 crash message: msg_data={msg_data}, msg_value={msg_value}")
            mult = None
            if isinstance(msg_data, dict):
                mult = (msg_data.get("gameCrash") or msg_data.get("crashPoint")
                        or msg_data.get("crash") or msg_data.get("point")
                        or msg_data.get("multiplier") or msg_data.get("value"))
                logger.info(f"[MONITOR] Extracted mult from dict: {mult}")
            elif isinstance(msg_value, dict):
                mult = msg_value.get("gameCrash")
            elif isinstance(msg_value, (int, float)):
                mult = msg_value
            logger.info(f"[MONITOR] Final mult: {mult}, latest_crash will be: {self.latest_crash}")
            if mult:
                self.latest_crash = float(mult)
                self.metrics.final_crash = float(mult)
            self.metrics.has_crash = True
            # Capture round duration before reset
            if self.metrics.start_time and self._last_tick_time:
                self.metrics.round_duration_ms = self._last_tick_time - self.metrics.start_time
            # Capture first profit delta before reset
            if self.metrics.first_profit_time and self.metrics.start_time:
                self.metrics.first_profit_delta_ms = self.metrics.first_profit_time - self.metrics.start_time
            self.round_active = False
            self.current_multiplier = 0.0
            self._last_tick_time = None
            logger.info(f"[MONITOR] Calling on_crash callbacks with crash={self.latest_crash}")
            for cb in self.on_crash_callbacks:
                cb(self.latest_crash)
            self.metrics.reset()

        elif msg_type in ("cashout", "cash_out") or msg_type == "1505":
            # 1505 = cashout event channel
            if isinstance(msg_data, dict):
                mult = msg_data.get("multiplier") or msg_data.get("value") or msg_data.get("at")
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
            bal = msg_data.get("balance") or msg_data.get("amount") or msg_data.get("value")
            if bal:
                self.balance = float(bal)

        for cb in self.on_ws_message_callbacks:
            cb(msg_type, msg_data)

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

    def get_round_metrics_summary(self) -> dict:
        """Get all round metrics for database recording."""
        return {
            "tick_deltas": list(self.metrics.tick_deltas),
            "tick_count": len(self.metrics.tick_deltas),
            "cashout_count": self.metrics.cashout_count,
            "round_duration_ms": self.metrics.round_duration_ms,
            "first_profit_delta_ms": getattr(self.metrics, 'first_profit_delta_ms', 0.0),
            "max_multiplier": self.metrics.max_multiplier,
            "profit_count": self.metrics.profit_count,
        }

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

    def _check_has_active_bet(self) -> bool:
        """Check if a bet is already active (Cash Out button visible)."""
        try:
            cashout_btn = self.page.locator("button:has-text('Cash Out'), button:has-text('Cashout')").first
            if cashout_btn.count() > 0:
                return True
        except Exception:
            pass
        return False

    def is_betting_open(self) -> bool:
        # Prevent double-betting in same round
        if self._check_has_active_bet():
            return False
        if time.time() - getattr(self, '_last_bet_time', 0) < 2:
            return False
        try:
            btn = self.page.locator(config.SELECTORS["bet_button"]).first
            if btn.count() > 0:
                return btn.is_enabled()
        except Exception as exc:
            logger.warning("is_betting_open error: %s", exc)
        return False

    def place_bet(self, amount: float, auto_cashout: float) -> bool:
        # DOUBLE-BET GUARD: never place a bet if already active
        if self._check_has_active_bet():
            logger.warning("place_bet: already have an active bet, skipping")
            return False

        # Record attempt time for rate limiting (even if this attempt fails)
        self._last_bet_time = time.time()

        try:
            inp = self.page.locator(config.SELECTORS["bet_input"]).first
            if inp.count() == 0:
                logger.warning("place_bet: bet input not found")
                return False

            bal_before = self.get_balance_from_dom()
            inp.fill(str(int(amount)))
            self.page.wait_for_timeout(150)
            c = self.page.locator(config.SELECTORS["bet_input"]).nth(1)
            if c.count() > 0:
                c.fill(f"{auto_cashout:.2f}")
                self.page.wait_for_timeout(150)

            btn = self.page.locator(config.SELECTORS["bet_button"]).first
            if btn.count() == 0 or not btn.is_enabled():
                logger.warning("place_bet: bet button not available")
                return False

            btn.evaluate("el => el.click()")
            self.page.wait_for_timeout(1500)

            for _ in range(5):
                bal_after = self.get_balance_from_dom()
                if bal_after > 0 and bal_before - bal_after >= amount * 0.9:
                    logger.info("Bet placed: KES %d @ %.2fx  bal=%s->%s",
                                int(amount), auto_cashout, bal_before, bal_after)
                    return True
                self.page.wait_for_timeout(600)

            logger.warning("place_bet: balance did not decrease (bal %s)", bal_before)
        except Exception as exc:
            logger.error("place_bet error: %s", exc)
        return False

    def cashout(self) -> bool:
        """Attempt to manually cash out during an active round"""
        try:
            for attempt in range(5):
                cashout_btn = self.page.locator("button:has-text('Cash Out'), button:has-text('Cashout')").first
                if cashout_btn.count() == 0:
                    logger.warning("cashout: cashout button not found")
                    return False

                if not cashout_btn.is_enabled():
                    self.page.wait_for_timeout(200)
                    continue

                bal_before = self.get_balance_from_dom()
                cashout_btn.evaluate("el => el.click()")
                self.page.wait_for_timeout(1000)
                bal_after = self.get_balance_from_dom()

                if bal_after > bal_before:
                    logger.info("Cashed out successfully: bal %s->%s", bal_before, bal_after)
                    return True

                self.page.wait_for_timeout(300)

            logger.warning("cashout: all attempts failed")
            return False
        except Exception as exc:
            logger.error("cashout error: %s", exc)
            return False

    def get_cashout_button_state(self) -> dict:
        """Check if cashout button is available and enabled"""
        try:
            cashout_btn = self.page.locator("button:has-text('Cash Out'), button:has-text('Cashout')").first
            if cashout_btn.count() == 0:
                return {"available": False, "enabled": False, "multiplier": None}

            enabled = cashout_btn.is_enabled()
            try:
                btn_text = cashout_btn.text_content() or ""
                import re as _re
                mult_match = _re.search(r'[\d.]+x', btn_text, _re.IGNORECASE)
                multiplier = float(mult_match.group()[:-1]) if mult_match else self.current_multiplier
            except:
                multiplier = self.current_multiplier

            return {
                "available": True,
                "enabled": enabled,
                "multiplier": multiplier
            }
        except Exception as exc:
            logger.warning("get_cashout_button_state error: %s", exc)
            return {"available": False, "enabled": False, "multiplier": None}

    def cashout_now(self) -> bool:
        """Fast aggressive cashout attempt for mid-round early exit"""
        try:
            cashout_btn = self.page.locator("button:has-text('Cash Out'), button:has-text('Cashout')").first
            if cashout_btn.count() == 0:
                logger.warning("cashout_now: button not found")
                return False

            if not cashout_btn.is_enabled():
                return False

            bal_before = self.get_balance_from_dom()
            cashout_btn.evaluate("el => el.click()")
            self.page.wait_for_timeout(600)
            bal_after = self.get_balance_from_dom()

            if bal_after > bal_before:
                logger.info("cashout_now: SUCCESS bal %s->%s mult=%.2f",
                           bal_before, bal_after, self.current_multiplier)
                return True

            logger.warning("cashout_now: failed bal %s->%s", bal_before, bal_after)
            return False
        except Exception as exc:
            logger.error("cashout_now error: %s", exc)
            return False

    def get_current_multiplier(self) -> float:
        """Get current multiplier during active round"""
        try:
            game_div = self.page.locator(".crash-point, [class*='crash'], .multiplier").first
            if game_div.count() > 0:
                text = game_div.text_content() or ""
                import re
                match = re.search(r'([\d.]+)', text)
                if match:
                    return float(match.group(1))
        except Exception:
            pass
        return self.current_multiplier

    def get_active_bet_info(self) -> dict:
        """Get current active bet details"""
        try:
            inp = self.page.locator(config.SELECTORS["bet_input"])
            if inp.count() < 2:
                return {"has_bet": False}

            bet_amount_text = inp.first.text_content() or ""
            cashout_text = inp.nth(1).text_content() or ""

            import re
            amount_match = re.search(r'[\d,]+', bet_amount_text)
            cashout_match = re.search(r'[\d.]+', cashout_text)

            return {
                "has_bet": True,
                "amount": float(amount_match.group().replace(",", "")) if amount_match else 0,
                "auto_cashout": float(cashout_match.group()) if cashout_match else 0,
                "current_multiplier": self.current_multiplier,
                "round_active": self.round_active
            }
        except Exception as exc:
            logger.warning("get_active_bet_info error: %s", exc)
            return {"has_bet": False}


