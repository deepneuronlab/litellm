from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from starlette.applications import Starlette


def restrict_dnl_ingress(app: "Starlette") -> None:
    app.state.dnl_settings_forbidden = True  # rebind-ok: attach the ingress policy to this app instance


def dnl_ingress_is_restricted(app_state: object) -> bool:
    return getattr(app_state, "dnl_settings_forbidden", False) is True


def enforce_dnl_ingress(settings: Mapping[str, object], *, app_state: object) -> None:
    if dnl_ingress_is_restricted(app_state) and any(key.startswith("dnl_") for key in settings):
        raise ValueError("DNL general_settings require the monolithic FastAPI proxy without Rust-first ingress")
