"""Account on this computer: the login file shared with the Ukiyo CLI and the ComfyUI extension."""
import uuid

from . import creds
from .api import ApiError, UkiyoApi
from .rental import money, to_minor

MINIMUM_MINOR = 500            # Ukiyo's minimum for a spending limit and for a card top-up


class SetupError(Exception):
    pass


def connect():
    """The API client for the saved login, or None when this computer has no login."""
    cred = creds.load()
    return UkiyoApi(token=cred.token) if cred else None


def _amount(console, prompt, given):
    """A dollar amount of at least $5.00, from the flag or from the keyboard."""
    if given is not None:
        minor = to_minor(given)
        if minor is None or minor < MINIMUM_MINOR:
            raise SetupError(f"'{given}' is not an amount of at least {money(MINIMUM_MINOR)}.")
        return minor
    while True:
        text = console.ask(prompt)
        if not text:
            raise SetupError("No amount was given.")
        minor = to_minor(text)
        if minor is not None and minor >= MINIMUM_MINOR:
            return minor
        console.say(f"Type an amount of at least {money(MINIMUM_MINOR)}, for example 20.00.")


def create(console, *, accept_terms=None, limit=None):
    """Create the account. Returns the API client. Never overwrites an existing login."""
    public = UkiyoApi()
    terms = public.terms()
    console.say(f"Ukiyo Terms, version {terms['version']}: {terms.get('url', 'https://u-kiyo.ai/terms/')}")
    if accept_terms is not None:
        if accept_terms != terms["version"]:
            raise SetupError(f"The current Terms version is {terms['version']}, not {accept_terms}.")
    elif console.ask("Type yes to accept the Terms: ").lower() != "yes":
        raise SetupError("The Terms were not accepted. No account was created.")
    console.say("Set a lifetime spending limit for this login. It can never spend more than this in total, "
                "and the limit cannot be raised later.")
    limit_minor = _amount(console, "Spending limit in dollars (at least 5.00): ", limit)
    answer = public.signup(str(uuid.uuid4()), terms["version"], terms["sha256"], limit_minor)
    key_id = (answer.get("key") or {}).get("id")
    creds.save_new(creds.Credential(creds.api_origin(), answer["token"], key_id))
    console.say(f"Account created. The login is saved in {creds.path()}.")
    return UkiyoApi(token=answer["token"])


def add_funds(console, api, *, amount=None, wait_seconds=900):
    """Print a Stripe link for a card top-up and wait for the balance to change."""
    amount_minor = _amount(console, "Amount to add in dollars (at least 5.00): ", amount)
    before = api.balance().get("availableMinor", 0)
    link = api.topup(str(uuid.uuid4()), amount_minor)["checkoutUrl"]
    console.say(f"Pay {money(amount_minor)} by card on Stripe's page:")
    console.say("  " + link)
    console.open(link)
    console.say("Waiting for the payment. Press Ctrl-C to stop waiting; a payment still arrives.")
    waited = 0
    try:
        while waited < wait_seconds:
            console.sleep(5)
            waited += 5
            now = api.balance().get("availableMinor", 0)
            if now != before:
                console.say(f"Balance: {money(now)}")
                return now
    except KeyboardInterrupt:
        pass
    console.say("The payment has not arrived yet. Run the command again to see the balance.")
    return before


def setup(console, *, accept_terms=None, limit=None, add=None, skip_funds=False):
    """`setup`: create the account when there is none, show the balance, offer to add funds."""
    api = connect()
    if api is None:
        api = create(console, accept_terms=accept_terms, limit=limit)
    else:
        console.say(f"This computer already has a Ukiyo login ({creds.path()}).")
    balance = api.balance().get("availableMinor", 0)
    console.say(f"Balance: {money(balance)}")
    if skip_funds:
        return api
    if add is not None or (console.interactive and console.confirm("Add funds by card now?", default=balance < MINIMUM_MINOR)):
        add_funds(console, api, amount=add)
    return api


def ensure(console):
    """The API client, running setup first when this computer has no login."""
    api = connect()
    if api is not None:
        return api
    if not console.interactive:
        raise SetupError("No Ukiyo account on this computer. Run: ukiyo-unsloth setup")
    console.say("No Ukiyo account on this computer yet. Setting one up first.")
    return setup(console)


__all__ = ["ApiError", "SetupError", "add_funds", "connect", "create", "ensure", "setup"]
