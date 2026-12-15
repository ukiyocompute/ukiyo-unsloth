"""The part every integration shares: rent a GPU under a cap (or rejoin the one that is running),
reach it, and end it with the final charge. An integration adds only what it installs and serves."""
import signal

from . import ssh
from .api import ApiError
from .rental import Rental, RentalError, find_offer, money, offer_lines, to_minor


class LaunchError(Exception):
    pass


def cap_minor(console, given):
    """The session cap in cents, from the flag or from the keyboard. No default: the customer decides."""
    text = given
    if text is None:
        if not console.interactive:
            raise LaunchError("Give a session cap in dollars with --cap, for example --cap 3.00.")
        text = console.ask("Session cap in dollars (the most this session may cost): ")
    minor = to_minor(text)
    if minor is None or minor <= 0:
        raise LaunchError(f"'{text}' is not a dollar amount above 0.")
    return minor


def bring_up(console, api, name, *, gpu, count, cap, make_remote=ssh.Remote, poll_seconds=5):
    """Returns (rental, remote, fresh). fresh is False when a running session was rejoined."""
    rental = Rental(api, name, poll_seconds=poll_seconds, sleep=console.sleep)
    saved = rental.load()
    if saved and saved.get("rentalId"):
        # From here a rental is known to exist. Whatever goes wrong while rejoining it, it is stopped, not left billing.
        try:
            view = rental.status()
            if view.get("status") in ("ACTIVE", "PROVISIONING"):
                console.say("A GPU session from before is still running and still being billed. Rejoining it.")
                rental.wait_active(lambda _: console.say("  waiting for the GPU…"))
                return rental, make_remote(rental.access()), False
        except BaseException as error:
            finish(console, rental)
            if isinstance(error, ApiError):
                raise LaunchError("Could not rejoin the session that was started earlier, so it was stopped: "
                                  + error.message) from None
            raise
        finish(console, rental)                             # it ended by itself: report it, then start anew
        rental = Rental(api, name, poll_seconds=poll_seconds, sleep=console.sleep)
    elif saved:
        finish(console, rental)                             # a request that never completed: settle it first
        rental = Rental(api, name, poll_seconds=poll_seconds, sleep=console.sleep)

    budget = cap_minor(console, cap)
    offers = api.offers()
    offer = find_offer(offers, gpu, count)
    if offer is None:
        raise LaunchError(f"No GPU called '{gpu}' x{count} is offered right now. Available:\n" + "\n".join(offer_lines(offers)))
    balance = api.balance().get("availableMinor", 0)
    if budget > balance:
        raise LaunchError(f"Your balance is {money(balance)}. Add funds with `ukiyo-unsloth setup` or lower the cap.")
    minutes = budget * 60 // offer["hourlyPriceMinor"]
    console.say(f"Renting {offer.get('name') or offer['gpuModel']} at {money(offer['hourlyPriceMinor'])}/h with a "
                f"{money(budget)} cap.")
    console.say(f"This session never costs more than {money(budget)}, even if this computer is off. That is up to "
                f"{minutes} minutes; it may end sooner because Ukiyo keeps a safety reserve.")
    # Once the request is sent, a rental may exist even if its answer never arrives. Every way out of this
    # block except Ukiyo's own refusal therefore goes through finish(), which finds that rental by its key.
    try:
        try:
            rental.start(offer, budget)
        except ApiError as error:
            raise LaunchError(f"Ukiyo did not start the GPU: {error.message}. Nothing was charged. "
                              "Try another GPU or a higher cap.") from None
        console.say("Waiting for the GPU. You are billed only once it is active.")
        rental.wait_active(lambda _: console.say("  still starting…"))
        return rental, make_remote(rental.access()), True
    except LaunchError:
        raise                                               # refused: nothing exists and nothing was saved
    except BaseException:
        finish(console, rental)                             # never leave a rental behind
        raise


def _tell(console, text):
    """Say it if the terminal is still there. A closed or broken terminal never gets in the way of a stop."""
    try:
        console.say(text)
    except Exception:
        pass


def finish(console, rental):
    """End the rental and report the charge. Safe to call twice.

    From the first line until Ukiyo has accepted the stop, Ctrl-C, a kill and a closed terminal are only noted.
    However many arrive, and whenever, the loop goes round again; nothing leaves it but a finished stop."""
    def noted(signum, frame):
        _tell(console, "Still stopping. The session is not left running; please wait.")

    previous = {}
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        try:
            previous[name] = signal.signal(getattr(signal, name), noted)
        except (AttributeError, ValueError):
            pass                                            # no such signal here, or not the main thread
    notes, result = ["Stopping the GPU session…"], None
    try:
        while True:
            try:
                try:
                    if not (rental.record or rental.load()):
                        return None
                except (OSError, ValueError, RentalError):
                    if not rental.record:
                        return None                         # nothing in memory and nothing readable: nothing was sent
                while notes:
                    _tell(console, notes.pop(0))
                result = rental.stop(on_wait=lambda _: None)
                break
            except KeyboardInterrupt:
                notes.append("Still stopping. The session is not left running; please wait.")
    finally:
        for name, handler in previous.items():
            try:
                signal.signal(getattr(signal, name), handler)
            except (ValueError, TypeError):
                pass
    if result is None:
        return None
    if result["chargeFinal"]:
        _tell(console, f"Final charge: {money(result['chargedMinor'])}")
    else:
        _tell(console, f"The GPU is stopped. Charged so far: {money(result['chargedMinor'])}; "
                       "Ukiyo confirms the final amount a few minutes later.")
    if result.get("reason") == "order_limit_reached":
        _tell(console, "The session ended because it reached its cap.")
    return result


__all__ = ["LaunchError", "RentalError", "bring_up", "cap_minor", "finish"]
