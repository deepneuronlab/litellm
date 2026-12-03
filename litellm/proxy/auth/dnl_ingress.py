from collections.abc import Mapping


def enforce_dnl_ingress(settings: Mapping[str, object], *, non_monolithic: bool) -> None:
    if non_monolithic and any(key.startswith("dnl_") for key in settings):
        raise ValueError("DNL general_settings require the monolithic FastAPI proxy without Rust-first ingress")
