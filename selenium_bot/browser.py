import time
import logging
import re
from typing import Optional, List, Tuple

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.remote.webelement import WebElement
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
import selenium.common.exceptions as exc

import config

logger = logging.getLogger(__name__)


class BrowserManager:
    def __init__(self, headless: bool = False):
        self.headless = headless
        self.driver: Optional[webdriver.Chrome] = None
        self._round_count = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.quit()

    def start(self):
        opts = Options()
        if self.headless:
            opts.add_argument("--headless=new")
        opts.add_argument("--disable-blink-features=AutomationControlled")
        opts.add_argument("--no-sandbox")
        opts.add_argument("--disable-dev-shm-usage")
        opts.add_experimental_option("excludeSwitches", ["enable-automation"])
        opts.add_experimental_option("useAutomationExtension", False)

        service = Service(ChromeDriverManager().install())
        self.driver = webdriver.Chrome(service=service, options=opts)
        self.driver.implicitly_wait(config.IMPLICIT_WAIT)
        self.driver.set_page_load_timeout(config.PAGE_LOAD_TIMEOUT)
        logger.info("Browser started")

    def quit(self):
        if self.driver:
            try:
                self.driver.quit()
            except Exception:
                pass
            self.driver = None
            logger.info("Browser quit")

    def navigate(self, url: str = None):
        self.driver.get(url or config.URL)
        time.sleep(3)

    # --- Helpers ---

    def _find(self, selector: str, timeout: int = None, multiple: bool = False):
        """Find element(s) by a CSS or XPath selector."""
        t = timeout or config.IMPLICIT_WAIT
        alternatives = [s.strip() for s in selector.split(", ") if s.strip()]
        for alt in alternatives:
            try:
                if alt.startswith("/") or alt.startswith("("):
                    by = By.XPATH
                else:
                    by = By.CSS_SELECTOR
                if multiple:
                    return WebDriverWait(self.driver, t).until(
                        EC.presence_of_all_elements_located((by, alt))
                    )
                return WebDriverWait(self.driver, t).until(
                    EC.element_to_be_clickable((by, alt))
                )
            except exc.TimeoutException:
                continue
        return [] if multiple else None

    def _click_first_matching(self, *selectors) -> bool:
        for sel in selectors:
            el = self._find(sel, timeout=3)
            if el:
                try:
                    el.click()
                    return True
                except Exception:
                    continue
        return False

    def _text(self, el: WebElement, default: str = "0") -> str:
        try:
            return el.text.strip() or default
        except Exception:
            return default

    # --- Site actions ---

    def skip_tutorial(self):
        self._click_first_matching(*config.SELECTORS["skip_tutorial"].split(", "))

    def login(self, phone: str, password: str) -> bool:
        try:
            self.navigate(config.URL + "login")
            time.sleep(2)

            phone_el = self._find(config.SELECTORS["phone_input"], timeout=5)
            if not phone_el:
                logger.error("Phone input not found")
                return False
            phone_el.clear()
            phone_el.send_keys(phone)

            pass_el = self._find(config.SELECTORS["password_input"], timeout=5)
            if not pass_el:
                logger.error("Password input not found")
                return False
            pass_el.clear()
            pass_el.send_keys(password)

            btn = self._find(config.SELECTORS["login_button"], timeout=5)
            if not btn:
                logger.error("Login button not found")
                return False
            btn.click()
            time.sleep(3)

            self.skip_tutorial()
            logger.info("Login successful")
            return True
        except Exception as e:
            logger.error("Login failed: %s", e)
            return False

    def get_balance(self) -> float:
        try:
            el = self._find("//*[contains(text(),'KES')]", timeout=2)
            if el:
                text = self._text(el, "")
                match = re.search(r"KES\s*([\d,]+\.?\d*)", text, re.IGNORECASE)
                if match:
                    return float(match.group(1).replace(",", ""))
        except Exception:
            pass
        return 0.0

    def place_bet(self, amount: float, target: float) -> bool:
        try:
            bet_input = self._find(config.SELECTORS["bet_input"])
            if not bet_input:
                logger.warning("Bet input not found")
                return False
            bet_input.click()
            bet_input.send_keys(Keys.CONTROL + "a")
            bet_input.send_keys(Keys.DELETE)
            bet_input.send_keys(str(int(amount)))

            cashout_input = self._find(config.SELECTORS["cashout_input"])
            if cashout_input:
                cashout_input.click()
                cashout_input.send_keys(Keys.CONTROL + "a")
                cashout_input.send_keys(Keys.DELETE)
                cashout_input.send_keys(str(target))
            time.sleep(0.3)

            btn = self._find(config.SELECTORS["bet_button"])
            if not btn:
                logger.warning("Bet button not found")
                return False
            btn.click()
            self._round_count += 1
            logger.info("Bet placed: KES %d @ %.2fx", int(amount), target)
            return True
        except Exception as e:
            logger.error("Bet placement failed: %s", e)
            return False

    def cashout_now(self) -> bool:
        try:
            btn = self._find("//button[contains(.,'Cash out')]", timeout=2)
            if btn:
                btn.click()
                return True
        except Exception:
            pass
        return False

    def wait_for_bet_button(self, timeout: int = 30) -> bool:
        try:
            WebDriverWait(self.driver, timeout).until(
                EC.element_to_be_clickable((By.CSS_SELECTOR, config.SELECTORS["bet_button"]))
            )
            return True
        except exc.TimeoutException:
            return False

    def is_bet_open(self) -> bool:
        try:
            btn = WebDriverWait(self.driver, 2).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, config.SELECTORS["bet_button"]))
            )
            return btn is not None and btn.is_enabled()
        except exc.TimeoutException:
            return False

    # --- Scraping ---

    def _parse_crash(self, text: str) -> float:
        """Extract crash value from text like '1.42x', '1.42', '×1.42'."""
        for pat in [r"(\d+\.\d+)\s*x", r"x\s*(\d+\.\d+)", r"(\d+\.\d+)"]:
            match = re.search(pat, text, re.IGNORECASE)
            if match:
                try:
                    return float(match.group(1))
                except ValueError:
                    pass
        return 0.0

    def _find_crash_table(self):
        try:
            tables = self.driver.find_elements(By.CSS_SELECTOR, "table")
            for table in tables:
                if not table.is_displayed():
                    continue
                text = table.text
                if re.search(r'bust\s*@', text, re.IGNORECASE):
                    return table
                nums = re.findall(r'(\d+\.\d+)\s*x', text, re.IGNORECASE)
                if len(nums) >= 3:
                    return table
        except Exception:
            pass
        return None

    def scrape_latest_crash(self) -> float:
        try:
            table = self._find_crash_table()
            if table:
                nums = re.findall(r'(\d+\.\d+)\s*x', table.text, re.IGNORECASE)
                if nums:
                    return float(nums[0])
        except Exception:
            pass
        return 0.0

    def scrape_crash_history(self, limit: int = 50) -> List[float]:
        try:
            table = self._find_crash_table()
            if table:
                nums = re.findall(r'(\d+\.\d+)\s*x', table.text, re.IGNORECASE)
                seen = set()
                unique = []
                for n in nums:
                    val = float(n)
                    if val > 0 and val not in seen:
                        seen.add(val)
                        unique.append(val)
                return unique[:limit]
        except Exception:
            pass
        return []

    # --- Round lifecycle ---

    @property
    def round_count(self) -> int:
        return self._round_count

    def get_bet_button_state(self) -> Tuple[bool, bool]:
        try:
            btn = WebDriverWait(self.driver, 2).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, config.SELECTORS["bet_button"]))
            )
            return btn.is_enabled(), btn.is_displayed()
        except exc.TimeoutException:
            return False, False
