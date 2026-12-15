"""One rented GPU, from the rent request to the final charge.

The rules are the ones the Ukiyo ComfyUI extension follows: the request and its
key are saved before anything is sent, a rent request is repeated only with the
same key and body, and a stop keeps trying until Ukiyo accepts it.
"""
import json
import os
import time
import uuid

from . import creds
from .api import ApiError

REFUSED = (400, 402, 409, 422)          # answers that prove a rent request created nothing
ENDED = ("FAILED", "TERMINATED", "TERMINATING")


class RentalError(Exception):
    pass


def money(minor):
    return f"${(minor or 0) / 100:.2f}"


def to_minor(text):
    """'3', '3.5' or '3.50' in dollars to cents. None when it is not a plain amount."""
    text = str(text).strip().lstrip("$")
    whole, _, cents = text.partition(".")
    if not whole.isdigit() or (cents and (not cents.isdigit() or len(cents) > 2)) or (text.endswith(".")):
        return None
    return int(whole) * 100 + int((cents + "00")[:2])


def find_offer(offers, gpu, count=1):
    """The offer whose model or name matches what was typed, ignoring case, spaces and 'NVIDIA'."""
    plain = lambda value: "".join(str(value or "").upper().replace("NVIDIA", "").split())
    wanted = plain(gpu)
    matches = [o for o in offers if o.get("gpuCount", 1) == count and wanted
               and wanted in (plain(o.get("gpuModel")), plain(o.get("name")))]
    return min(matches, key=lambda o: o["hourlyPriceMinor"]) if matches else None


def offer_lines(offers):
    rows = sorted(offers, key=lambda o: (o.get("gpuCount", 1), o["hourlyPriceMinor"]))
    return [f"  {o.get('gpuModel')}{' x' + str(o['gpuCount']) if o.get('gpuCount', 1) > 1 else ''}"
            f"  {o.get('vramGb', '?')} GB  {money(o['hourlyPriceMinor'])}/h" for o in rows]


class Rental:
    def __init__(self, api, name, *, poll_seconds=5, sleep=time.sleep):
        self.api, self.name, self.poll_seconds, self.sleep = api, name, poll_seconds, sleep
        self.record = None

    # ---------- the saved record: ~/.ukiyo/<name>-session.json ----------
    def path(self):
        return creds.directory() / f"{self.name}-session.json"

    def load(self):
        try:
            fd = creds.open_private(self.path(), os.O_RDONLY)
        except FileNotFoundError:
            return None
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict) or not isinstance(data.get("idempotencyKey"), str):
            raise RentalError("The saved session file is damaged: " + str(self.path()))
        self.record = data
        return data

    def save(self):
        creds.ensure_directory()
        temp = self.path().with_suffix(".tmp")
        try:
            os.unlink(temp)
        except FileNotFoundError:
            pass
        fd = creds.open_private(temp, os.O_WRONLY, create=True)
        try:
            try:
                creds.write_all(fd, (json.dumps(self.record) + "\n").encode())
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(temp, self.path())
        except BaseException:
            try:
                os.unlink(temp)         # a save that failed leaves nothing behind
            except OSError:
                pass
            raise

    def clear(self):
        self.record = None
        try:
            os.unlink(self.path())
        except OSError:
            pass

    def note(self, **values):
        self.record.update(values)
        self.save()

    # ---------- start ----------
    def start(self, offer, budget_minor):
        """Rent. Raises ApiError when Ukiyo refuses; in that case nothing exists and nothing is saved."""
        if self.record or self.load():
            raise RentalError("A GPU session already exists.")
        request = {"gpuModel": offer["gpuModel"], "gpuCount": offer.get("gpuCount", 1),
                   "maxHourlyPriceMinor": offer["hourlyPriceMinor"], "budgetMinor": budget_minor}
        # The key and the request are on disk BEFORE anything is sent.
        self.record = {"idempotencyKey": str(uuid.uuid4()), "request": request, "rentalId": None,
                       "deploymentId": None, "budgetMinor": budget_minor,
                       "hourlyPriceMinor": offer["hourlyPriceMinor"], "startedAt": int(time.time() * 1000)}
        try:
            self.save()
        except BaseException:
            self.record = None          # not saved, so not sent: there is no request for anyone to recover
            raise
        try:
            rental = self._rent()
        except ApiError:
            self.clear()                # refused: no rental exists, so there is nothing to stop or to pay
            raise
        self._adopt(rental)
        return rental

    def _rent(self, on_retry=None):
        request = self.record["request"]
        while True:
            try:
                return self.api.rent(self.record["idempotencyKey"], gpu_model=request["gpuModel"],
                                     gpu_count=request["gpuCount"], budget_minor=request["budgetMinor"],
                                     max_hourly_price_minor=request["maxHourlyPriceMinor"])
            except ApiError as error:
                # Only a refusal by Ukiyo's rental rules proves that this key created nothing. Anything else
                # (a lost answer, a server error, a rate limit) proves nothing: same key, same body, again.
                if error.status in REFUSED:
                    raise
                if on_retry:
                    on_retry()
                self.sleep(self.poll_seconds)

    def _adopt(self, rental):
        deployment = rental.get("deployment") or {}
        self.record.update(
            rentalId=rental.get("rentalId") or self.record.get("rentalId"),
            deploymentId=rental.get("deploymentId") or deployment.get("id") or self.record.get("deploymentId"),
            hourlyPriceMinor=rental.get("hourlyPriceMinor") or self.record["hourlyPriceMinor"])
        try:
            self.save()
        except OSError:
            pass            # a full or broken disk must not lose track of a rental: the key saved before sending still finds it

    def status(self):
        rental = self.api.rental(self.record["rentalId"])
        self._adopt(rental)
        return rental

    def wait_active(self, on_wait=None):
        """Wait until the GPU is active. Returns the rental. Raises RentalError when it ended instead."""
        while True:
            rental = self.status()
            if rental.get("status") == "ACTIVE":
                if not self.record.get("deploymentId"):
                    raise RentalError("Ukiyo reported the GPU as active without naming it.")
                return rental
            if rental.get("status") in ENDED:
                raise RentalError("The GPU could not be started." if rental.get("status") == "FAILED"
                                  else "The GPU stopped while it was starting.")
            if on_wait:
                on_wait(rental)
            self.sleep(self.poll_seconds)

    def access(self):
        """SSH access for ssh.Remote. Holds the private key: memory only, never saved, never printed."""
        answer = self.api.reveal(self.record["deploymentId"])
        return {**answer, "deploymentId": self.record["deploymentId"]}

    # ---------- stop ----------
    def stop(self, *, settle_seconds=900, on_wait=None):
        """End the rental and wait for the final charge. Returns {'chargedMinor', 'chargeFinal', 'reason'}.
        Keeps trying until Ukiyo accepts the stop; gives up waiting for the final figure after settle_seconds."""
        if not (self.record or self.load()):
            return None
        if not self.record.get("rentalId"):
            # Stopped while the rent request was in flight. The same key and body find that rental, if any.
            try:
                self._adopt(self._rent())
            except ApiError:
                self.clear()
                return {"chargedMinor": 0, "chargeFinal": True, "reason": None}
        while True:                                         # terminate until accepted
            try:
                self.api.terminate(self.record["rentalId"])
                break
            except ApiError as error:
                if error.status == 404:
                    break
                self.sleep(self.poll_seconds)
        rental, waited = {}, 0
        while True:
            try:
                rental = self.api.rental(self.record["rentalId"])
            except ApiError:
                pass
            ended = rental.get("status") in ("TERMINATED", "FAILED")
            if ended and rental.get("chargeFinal"):
                break
            if ended and waited >= settle_seconds:
                break                                       # the GPU is gone; only the final figure is still open
            if on_wait:
                on_wait(rental)
            self.sleep(self.poll_seconds)
            waited += self.poll_seconds
        result = {"chargedMinor": rental.get("chargedMinor") or 0, "chargeFinal": bool(rental.get("chargeFinal")),
                  "reason": (rental.get("deployment") or {}).get("terminationReason")}
        self.clear()
        return result
