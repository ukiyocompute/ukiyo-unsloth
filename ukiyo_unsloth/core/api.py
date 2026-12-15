"""One client for every Ukiyo API route the tool uses. Standard library only.

Same behaviour as the client in the Ukiyo ComfyUI extension and the CLI: no
redirects, 15 second timeout, same error envelope. The token is sent only to
the configured origin and is never logged.
"""
import json
import urllib.error
import urllib.request
from urllib.parse import quote

from . import creds

TIMEOUT_SECONDS = 15


class ApiError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _first(*values):
    return next((value for value in values if value is not None), None)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None                     # the 3xx answer is then raised as an HTTPError and refused below


class UkiyoApi:
    def __init__(self, base_url=None, token=None):
        self._base = creds.api_origin(base_url)
        self._token = token
        self._opener = urllib.request.build_opener(_NoRedirect, urllib.request.ProxyHandler({}))

    def __repr__(self):
        return f"UkiyoApi(base_url={self._base!r}, token={'<hidden>' if self._token else None})"

    def _hide(self, text):
        """Error text comes from the server; it must never carry the token back out."""
        return text.replace(self._token, "[hidden]") if self._token else text

    def _request(self, method, route, *, auth=True, idem=None, body=None):
        if auth and not self._token:
            raise ApiError(0, "UNAUTHENTICATED", "No Ukiyo login on this computer.")
        headers = {"Accept": "application/json", "User-Agent": "ukiyo-unsloth"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if auth:
            headers["Authorization"] = "Bearer " + self._token
        if idem is not None:
            headers["Idempotency-Key"] = idem
        # A request without a body must not claim a content type: the Ukiyo API answers that with a 500.
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self._base + "/api/v1" + route, data=data, headers=headers, method=method)
        try:
            with self._opener.open(request, timeout=TIMEOUT_SECONDS) as response:
                status, text = response.status, response.read().decode(errors="replace")
        except urllib.error.HTTPError as error:
            status, text = error.code, error.read().decode(errors="replace")
        except (urllib.error.URLError, OSError, ValueError):
            raise ApiError(0, "NETWORK_ERROR",
                           "The Ukiyo API did not answer. A write is retried only with the same key.") from None
        try:
            payload = json.loads(text)
        except ValueError:
            payload = None
        if 300 <= status < 400:
            raise ApiError(status, "REDIRECT_REFUSED", "The Ukiyo API answered with a redirect, which is refused.")
        if not 200 <= status < 300:
            top = payload if isinstance(payload, dict) else {}
            nested = top.get("error") if isinstance(top.get("error"), dict) else {}
            code = str(_first(nested.get("code"), top.get("code"), f"HTTP_{status}"))
            message = str(_first(nested.get("message"), top.get("message"), f"The Ukiyo API answered {status}."))
            raise ApiError(status, self._hide(code), self._hide(message))
        if not isinstance(payload, (dict, list)):
            raise ApiError(status, "INVALID_RESPONSE", "The Ukiyo API did not return JSON.")
        return payload.get("data", payload) if isinstance(payload, dict) else payload

    def terms(self):
        return self._request("GET", "/terms", auth=False)

    def offers(self):
        return self._request("GET", "/offers", auth=False)

    def me(self):
        return self._request("GET", "/me")

    def balance(self):
        return self._request("GET", "/billing/balance")

    def signup(self, idem, terms_version, terms_sha256, budget_limit_minor):
        body = {"budgetLimitMinor": budget_limit_minor, "maxConcurrentDeployments": 1,
                "termsAcceptance": {"version": terms_version, "sha256": terms_sha256, "accepted": True}}
        return self._request("POST", "/signup", auth=False, idem=idem, body=body)

    def topup(self, idem, amount_minor):
        return self._request("POST", "/billing/topups", idem=idem, body={"amountMinor": amount_minor})

    def rent(self, idem, *, gpu_model, gpu_count, max_hourly_price_minor, budget_minor):
        # All four are required: an omitted budget would commit the whole balance.
        body = {"gpuModel": gpu_model, "gpuCount": gpu_count,
                "maxHourlyPriceMinor": max_hourly_price_minor, "budgetMinor": budget_minor}
        return self._request("POST", "/rentals", idem=idem, body=body)

    def rental(self, rental_id):
        return self._request("GET", "/rentals/" + quote(rental_id, safe=""))

    def reveal(self, deployment_id):
        """Returns the SSH private key. The result is a secret: never log it."""
        return self._request("POST", "/deployments/" + quote(deployment_id, safe="") + "/credentials/reveal")

    def terminate(self, rental_id):
        return self._request("POST", "/rentals/" + quote(rental_id, safe="") + "/terminate")
