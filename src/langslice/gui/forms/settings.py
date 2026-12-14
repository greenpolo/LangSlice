"""The Settings tab's server side: connections and the agent model.

Read by ``GET settings``; changed by two ``POST`` endpoints the server
checks first (token, ``Host``, same-site ``Origin``, a JSON body):

- ``settings``: ``{connection?, model?, reasoning?}``, saved to the
  user's settings file (:mod:`langslice.providers.user_settings`); ``model`` and
  ``reasoning`` belong to the chosen connection (or ``connection`` in the same
  body);
- ``settings/key``: ``{provider, key}``, saved where LangSlice keeps keys
  (:func:`langslice.providers.credentials.save_api_key`,
  ``~/.langslice/provider_credentials.json``); the key is never sent back.

Every answer is :meth:`Settings.state`: presence words, never a key or a
token. Only the person at this window sets these; no agent tool calls here.
"""

from __future__ import annotations

from typing import Any

from langslice.providers import credentials as setup
from langslice.providers import user_settings as store
from langslice.providers.table import KEY_PROVIDERS, PROVIDERS

POSTS = ("settings", "settings/key")

IDLE_SIGNIN = {"running": False, "url": None, "error": None}


class SettingsError(ValueError):
    """A request the settings cannot take; its text is safe to show."""


class Settings:
    """The Settings tab's state and changes."""

    def state(self) -> dict[str, Any]:
        """What the tab shows: each connection's presence, the saved choices,
        the effective run location, the model choices."""
        saved = store.read()
        found = setup.connections()
        rows = []
        for item in PROVIDERS:
            name, label = item.name, item.label
            presence = found["providers"].get(name, {})
            configured = bool(presence.get("configured"))
            source = presence.get("source")
            if source == "environment":
                word = "Key set in the environment"
            else:
                word = "Key saved" if configured else "No key"
            rows.append(
                {
                    "id": name,
                    "label": label,
                    "kind": "key",
                    "present": configured,
                    "state": word,
                    "source": source,
                }
            )
        chosen = saved["connection"]
        models = store.agent_models()
        agent = {}
        for name in store.CONNECTIONS:
            entry = saved["agent"].get(name) or {}
            model = entry.get("model")
            agent[name] = {
                "models": models[name]["models"],
                "default": models[name]["default"],
                "model": store.model_name(name, model) if model else models[name]["default"],
                "saved": bool(model),
                "reasoning": entry.get("reasoning"),
            }
        return {
            "connections": rows,
            "connection": chosen,
            "agent": agent,
            "reasoning": list(store.REASONING),
            "signin": IDLE_SIGNIN,
            "settings_file": str(store.settings_file() or ""),
            "credentials_error": found["credentials_error"],
        }

    def post(self, resource: str, body: Any) -> dict[str, Any]:
        """Apply one POST; :class:`SettingsError` for a request it refuses."""
        if not isinstance(body, dict):
            raise SettingsError("Expected a JSON object.")
        if resource == "settings":
            self._save_choices(body)
        elif resource == "settings/key":
            provider = body.get("provider")
            if not isinstance(provider, str) or provider not in [
                item.name for item in KEY_PROVIDERS
            ]:
                raise SettingsError("Unknown API-key provider.")
            key = body.get("key")
            if not isinstance(key, str):
                raise SettingsError("Enter a key.")
            try:
                setup.save_api_key(provider, key)
            except ValueError:
                raise SettingsError(
                    "Enter a key without spaces, or check that "
                    "~/.langslice/provider_credentials.json is readable."
                ) from None
        else:
            raise SettingsError("Unknown settings request.")
        return self.state()

    def _save_choices(self, body: dict[str, Any]) -> None:
        if store.settings_file() is None:
            raise SettingsError("Settings are off in this environment (LANGSLICE_SETTINGS).")
        saved = store.read()
        if "connection" in body:
            if body["connection"] not in store.CONNECTIONS:
                raise SettingsError("Unknown connection.")
            saved["connection"] = body["connection"]
        if "model" in body or "reasoning" in body:
            connection = saved["connection"]
            if connection is None:
                raise SettingsError("Choose a connection first.")
            entry = dict(saved["agent"].get(connection) or {})
            if "model" in body:
                model = body["model"]
                if (
                    not isinstance(model, str)
                    or not model.strip()
                    or any(c.isspace() or ord(c) < 32 for c in model.strip())
                ):
                    raise SettingsError("Enter a model name without spaces.")
                entry["model"] = store.model_string(connection, model)
            if "reasoning" in body:
                reasoning = body["reasoning"] or None
                if reasoning is not None and reasoning not in store.REASONING:
                    raise SettingsError("Unknown reasoning effort.")
                entry["reasoning"] = reasoning
            saved["agent"][connection] = entry
        connection = saved["connection"]
        if connection and not (saved["agent"].get(connection) or {}).get("model"):
            default = store.agent_models()[connection]["default"]
            if default:
                saved["agent"][connection] = {
                    **(saved["agent"].get(connection) or {"reasoning": None}),
                    "model": store.model_string(connection, default),
                }
        store.write(saved)
