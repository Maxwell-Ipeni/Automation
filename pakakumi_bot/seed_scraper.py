import re
import json


class SeedScraper:
    STRATEGIES = [
        "css_class",
        "xpath_text",
        "regex_body",
        "regex_html",
        "attribute",
        "react_props",
        "localStorage",
    ]

    def __init__(self, page):
        self.page = page
        self.last_result = {}
        self.last_strategy = None

    def scrape(self) -> dict:
        result = {"server_seed": None, "client_seed": None, "nonce": 0}
        strategies = [
            self._scrape_regex_body,
            self._scrape_regex_html,
            self._scrape_css_class,
        ]
        for strategy in strategies:
            try:
                r = strategy()
                if r.get("server_seed"):
                    result.update(r)
                    self.last_strategy = strategy.__name__
                    break
            except Exception:
                continue
        self.last_result = result
        return result

    def _scrape_regex_body(self) -> dict:
        text = self.page.locator("body").text_content() or ""
        r = {"server_seed": None, "client_seed": None, "nonce": 0}
        ss = re.search(r'(?:server\s*seed|game\s*hash)[:\s]+([a-f0-9]{64})',
                       text, re.IGNORECASE)
        if ss:
            r["server_seed"] = ss.group(1)
        cs = re.search(r'client\s*seed[:\s]+(\S+)', text, re.IGNORECASE)
        if cs:
            r["client_seed"] = cs.group(1).strip().strip('"\'')
        nc = re.search(r'nonce[:\s]*(\d+)', text, re.IGNORECASE)
        if nc:
            r["nonce"] = int(nc.group(1))
        return r

    def _scrape_regex_html(self) -> dict:
        html = self.page.content()
        r = {"server_seed": None, "client_seed": None, "nonce": 0}
        ss = re.search(
            r'(?:server.?seed|game.?hash|hash)["\':\s]+([a-f0-9]{64})',
            html, re.IGNORECASE
        )
        if ss:
            r["server_seed"] = ss.group(1)
        cs = re.search(
            r'client.?seed["\':\s]+([a-zA-Z0-9_\-]+)',
            html, re.IGNORECASE
        )
        if cs:
            r["client_seed"] = cs.group(1)
        nc = re.search(r'nonce["\':\s]+(\d+)', html, re.IGNORECASE)
        if nc:
            r["nonce"] = int(nc.group(1))
        return r

    def _scrape_css_class(self) -> dict:
        r = {"server_seed": None, "client_seed": None, "nonce": 0}
        for cls in ["seed-value", "server-seed", "hash-value",
                     "round-hash", "provably-fair"]:
            el = self.page.locator(f".{cls}").first
            if el.count() > 0:
                text = el.text_content() or ""
                match = re.search(r'([a-f0-9]{64})', text, re.IGNORECASE)
                if match and not r["server_seed"]:
                    r["server_seed"] = match.group(1)
        for cls in ["client-seed", "player-seed"]:
            el = self.page.locator(f".{cls}").first
            if el.count() > 0:
                r["client_seed"] = (el.text_content() or "").strip()
        for cls in ["nonce", "round-nonce"]:
            el = self.page.locator(f".{cls}").first
            if el.count() > 0:
                text = el.text_content() or ""
                nums = re.findall(r'\d+', text)
                if nums:
                    r["nonce"] = int(nums[0])
        return r

    def get_summary(self) -> str:
        r = self.last_result
        has_seed = bool(r.get("server_seed"))
        return (
            f"Seed status: {'FOUND' if has_seed else 'NOT FOUND'} "
            f"(strategy: {self.last_strategy or 'none'})"
        )


def verify_seeds(server_seed: str, client_seed: str, nonce: int,
                 actual_crash: float, tolerance: float = 0.02) -> dict:
    import hash_utils
    computed = hash_utils.crash_point_from_seeds(
        server_seed, client_seed, nonce
    )
    match = abs(computed - actual_crash) < tolerance
    return {
        "server_seed": server_seed[:16] + "..." if server_seed else None,
        "client_seed": client_seed,
        "nonce": nonce,
        "actual_crash": actual_crash,
        "computed_crash": computed,
        "match": match,
        "diff": round(abs(computed - actual_crash), 4),
    }
