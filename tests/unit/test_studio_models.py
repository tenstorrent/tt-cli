# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""The studio catalog source and its merge with the support list."""

import os
from pathlib import Path

import pytest

from tenstorrent.errors import TTError
from tenstorrent.modelhub import hub
from tenstorrent.modelhub.catalog import ModelCatalog, ModelSupportSource
from tenstorrent.modelhub.studio import (
    STUDIO_OWN_MODELS,
    StudioModel,
    StudioModelsSource,
    studio_model_info,
)

DATA = Path(__file__).parent.parent / "fakes" / "data"
SMALL_SUPPORT = DATA / "model_support_small.json"


@pytest.fixture
def small_support(monkeypatch, served_catalog_only):
    monkeypatch.setenv("TT_MODEL_SUPPORT_PATH", str(SMALL_SUPPORT))


def _by_name(entries):
    return {m.name: m for m in entries}


def _own(name):
    return next(m for m in STUDIO_OWN_MODELS if m.name == name)


def test_studio_own_models_take_studios_shape():
    qwen = studio_model_info(_own("Qwen3.5-9B"))
    assert qwen.backends == ["studio"]
    assert qwen.tt_model_id is None  # that field is tt-inference-server's id
    assert qwen.hf_repo == "Qwen/Qwen3.5-9B"
    assert qwen.model_type == "llm"
    assert qwen.engines == ["vLLM"]
    assert qwen.param_count == 9
    assert qwen.devices["p150"].status == "EXPERIMENTAL"


def test_single_chip_models_are_widened_onto_the_multi_card_boards():
    """Studio's backend runs a P150 model on one chip of a P300x2/P300Cx4/P150X4/
    P150X8 box; listing only the p150 board would hide Qwen3.5-9B on a QuietBox."""
    qwen = studio_model_info(_own("Qwen3.5-9B"))
    assert set(qwen.hardware) == {"p150", "p300x2", "p300cx4", "p150x4", "p150x8"}
    assert qwen.devices["p150"].support_source == "spec"
    widened = qwen.devices["p300x2"]
    assert widened.support_source == "single-chip"
    assert widened.supported and "one chip" in widened.note
    # a model with its own P300x2 entry keeps it, and is not widened further
    big = studio_model_info(StudioModel("big", "org/big", ("p300x2",), "EXPERIMENTAL", 27))
    assert big.hardware == ["p300x2"]
    assert big.devices["p300x2"].support_source == "spec"


def test_studio_serves_the_whole_support_list_and_its_own_models(small_support):
    """Studio builds its catalog from tt's model_support.json at the same
    tt-inference-server release, so every support-list model is a studio model."""
    support = ModelSupportSource()
    names = [m.name for m in StudioModelsSource(support).entries()]
    assert set(names) == {m.name for m in support.entries()} | {
        m.name for m in STUDIO_OWN_MODELS
    }


def test_an_own_model_the_support_list_gains_is_not_listed_twice(small_support):
    support = ModelSupportSource()
    clash = StudioModel("Qwen3-32B", "Qwen/Qwen3-32B", ("p150",), "EXPERIMENTAL", 32)
    entries = StudioModelsSource(support, own=(clash,)).entries()
    assert [m.name for m in entries].count("Qwen3-32B") == 1


def test_the_support_list_wins_and_studio_is_kept_as_a_second_path(small_support):
    """A shared name keeps the support list's entry wholesale — its device marks
    and serve overrides — but studio stays in `backends`: studio deploys
    tt-inference-server's models too, and `tt serve X --studio` has to be able
    to ask for that. inference-server is listed first, as the default."""
    catalog = ModelCatalog()
    # `origin` names every source, so an unknown-model error can say where tt
    # looked. The support list is one of them; it is no longer the last.
    assert "model_support_small.json" in catalog.origin
    models = _by_name(catalog.list(cached_sizes={}))
    llama = models["Llama-3.1-8B-Instruct"]
    assert llama.backends == ["inference-server", "studio"]
    assert llama.tt_model_id == "Llama-3.1-8B-Instruct"
    assert llama.devices["p300x2"].tool_call_parser == "llama3_json"
    assert models["Qwen3-32B"].backends == ["inference-server", "studio"]
    assert models["Qwen3.5-9B"].backends == ["studio"]
    # support-list marks (whisper broken on p300x2) survive the merge
    assert models["whisper-large-v3"].backends == ["inference-server", "studio"]
    assert models["whisper-large-v3"].devices["p300x2"].supported is False


def test_merge_backends_orders_by_preference_and_dedupes():
    from tenstorrent.modelhub.catalog import merge_backends

    assert merge_backends(["studio"], ["inference-server"]) == ["inference-server", "studio"]
    assert merge_backends(["inference-server"], ["inference-server"]) == ["inference-server"]
    assert merge_backends(["studio"], ["other"]) == ["studio", "other"]


def test_find_resolves_a_studio_only_model_by_name_or_repo(small_support):
    catalog = ModelCatalog()
    assert catalog.find("qwen3.5-9b", cached_sizes={}).name == "Qwen3.5-9B"
    assert catalog.find("Qwen/Qwen3.5-9B", cached_sizes={}).name == "Qwen3.5-9B"


def test_studio_own_models_are_absent_from_the_bundled_support_list(monkeypatch):
    """The reason STUDIO_OWN_MODELS exists — once the spec carries one, drop it."""
    monkeypatch.delenv("TT_MODEL_SUPPORT_PATH", raising=False)
    bundled = {m.name for m in ModelSupportSource().entries()}
    assert not bundled & {m.name for m in STUDIO_OWN_MODELS}


# -- HF token seeding -----------------------------------------------------------------


class _Config:
    def get(self, key):
        return ""


def test_hf_token_prefers_the_shell(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    (tmp_path / "token").write_text("from-file\n")
    monkeypatch.setenv("HF_TOKEN", "from-env")
    assert hub.hf_token(_Config()) == ("from-env", "env")


def test_hf_token_falls_back_to_the_login_store(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    (tmp_path / "token").write_text("hf_abc\n")
    assert hub.hf_token(_Config()) == ("hf_abc", "hf-login")


def test_hf_token_honors_hf_token_path(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "home"))
    custom = tmp_path / "elsewhere"
    custom.write_text("hf_custom")
    monkeypatch.setenv("HF_TOKEN_PATH", str(custom))
    assert hub.hf_token(_Config()) == ("hf_custom", "hf-login")


def test_hf_token_is_none_without_any_source(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    assert hub.hf_token(_Config()) is None
    assert hub.hf_token(None) is None


# -- the token in tt's secrets store -------------------------------------------------
class _FakeStore:
    """Stands in for SecretsManager: a dict, plus a switch for a store that's down."""

    def __init__(self, values=None, down=False):
        self.values = dict(values or {})
        self.down = down

    def get(self, path):
        if self.down:
            raise TTError("down", reason="secrets.unreachable")
        return self.values.get(path)

    read_only = False

    def put(self, path, value):
        if self.down or self.read_only:
            raise TTError("down", reason="secrets.unreachable")
        self.values[path] = value

    def exists(self, path):
        return path in self.values

    def delete(self, path):
        self.values.pop(path, None)


def _no_shell_token(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path))


def test_hf_token_reads_tt_secrets_before_the_login_file(monkeypatch, tmp_path):
    _no_shell_token(monkeypatch, tmp_path)
    (tmp_path / "token").write_text("from-file\n")
    store = _FakeStore({hub.HF_TOKEN_SECRET: "from-store"})
    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: store)
    assert hub.hf_token(_Config()) == ("from-store", "tt-secrets")


def test_hf_token_still_prefers_the_shell_over_tt_secrets(monkeypatch, tmp_path):
    _no_shell_token(monkeypatch, tmp_path)
    monkeypatch.setenv("HF_TOKEN", "from-env")
    monkeypatch.setattr(hub, "hf_secrets_manager",
                        lambda config: _FakeStore({hub.HF_TOKEN_SECRET: "from-store"}))
    assert hub.hf_token(_Config()) == ("from-env", "env")


def test_hf_token_falls_back_to_the_file_when_the_store_is_down(monkeypatch, tmp_path):
    _no_shell_token(monkeypatch, tmp_path)
    (tmp_path / "token").write_text("from-file\n")
    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: _FakeStore(down=True))
    assert hub.hf_token(_Config()) == ("from-file", "hf-login")


def test_no_store_means_no_secrets_lookup(monkeypatch, tmp_path):
    """A config without tt's paths (or a machine without store keys) never builds a
    SecretsManager, so a plain pull pays nothing for the new source."""
    _no_shell_token(monkeypatch, tmp_path)
    assert hub.hf_secrets_manager(_Config()) is None
    assert hub.stored_hf_token(None) is None


def test_store_hf_token_checks_the_token_before_keeping_it(monkeypatch):
    store = _FakeStore()
    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: store)
    monkeypatch.setattr(hub, "hf_whoami", lambda token: "ada")
    assert hub.store_hf_token(_Config(), "  hf_abc\n") == "ada"
    assert store.values == {hub.HF_TOKEN_SECRET: "hf_abc"}


def test_a_refused_token_is_not_stored(monkeypatch):
    store = _FakeStore()
    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: store)

    def refuse(token):
        raise TTError("refused", reason="model.login.token_invalid")

    monkeypatch.setattr(hub, "hf_whoami", refuse)
    with pytest.raises(TTError) as err:
        hub.store_hf_token(_Config(), "hf_bad")
    assert err.value.reason == "model.login.token_invalid" and store.values == {}


def test_store_hf_token_needs_a_store(monkeypatch):
    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: None)
    with pytest.raises(TTError) as err:
        hub.store_hf_token(_Config(), "hf_abc")
    assert err.value.reason == "model.login.no_store"


def test_logout_hf_token(monkeypatch, tmp_path):
    _no_shell_token(monkeypatch, tmp_path)
    store = _FakeStore({hub.HF_TOKEN_SECRET: "hf_abc"})
    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: store)
    assert hub.logout_hf_token(_Config()) == hub.HfLogout(True)
    assert store.values == {}
    assert hub.logout_hf_token(_Config()) == hub.HfLogout(False)


def test_logout_with_the_store_down_and_nothing_else_to_remove_is_an_error(monkeypatch, tmp_path):
    _no_shell_token(monkeypatch, tmp_path)

    class Down(_FakeStore):
        def exists(self, path):
            raise TTError("down", reason="secrets.unreachable")

    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: Down())
    with pytest.raises(TTError) as err:
        hub.logout_hf_token(_Config())
    assert err.value.reason == "secrets.unreachable"


def test_a_pull_passes_the_token_huggingface_hub_cannot_find(monkeypatch, tmp_path):
    """snapshot_download looks for HF_TOKEN and its own file, not tt secrets."""
    _no_shell_token(monkeypatch, tmp_path)
    monkeypatch.setattr(hub, "hf_secrets_manager",
                        lambda config: _FakeStore({hub.HF_TOKEN_SECRET: "from-store"}))
    seen = {}

    def fake_download(kwargs, output):
        seen.update(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(hub, "_snapshot_download_with_xet_fallback", fake_download)
    model = type("M", (), {"name": "m", "hf_repo": "ns/private"})()
    monkeypatch.setattr(hub, "hf_cache_dir", lambda config: None)
    hub.download_weights(model, _Config())
    assert seen["token"] == "from-store"


# -- login_hf_token: tt secrets first, Hugging Face's own login file when they fail ---------

def test_login_keeps_the_token_in_tt_secrets(monkeypatch, tmp_path):
    _no_shell_token(monkeypatch, tmp_path)
    store = _FakeStore()
    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: store)
    monkeypatch.setattr(hub, "hf_whoami", lambda token: "ada")
    assert hub.login_hf_token(_Config(), " hf_abc\n") == hub.HfLogin("ada", "tt-secrets")
    assert store.values == {hub.HF_TOKEN_SECRET: "hf_abc"}
    assert not (tmp_path / "token").exists()


def test_login_falls_back_to_the_hf_file_when_the_store_is_down(monkeypatch, tmp_path):
    _no_shell_token(monkeypatch, tmp_path)
    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: _FakeStore(down=True))
    monkeypatch.setattr(hub, "hf_whoami", lambda token: "ada")
    token_file = tmp_path / "token"
    assert hub.login_hf_token(_Config(), "hf_abc") == hub.HfLogin(
        "ada", "hf-login", file=token_file, store_error="down"
    )
    assert token_file.read_text() == "hf_abc"
    assert token_file.stat().st_mode & 0o777 == 0o600
    # ...and every tt pull and serve finds it there.
    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: _FakeStore(down=True))
    assert hub.hf_token(_Config()) == ("hf_abc", "hf-login")


def test_login_falls_back_to_the_hf_file_without_a_store(monkeypatch, tmp_path):
    _no_shell_token(monkeypatch, tmp_path)
    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: None)
    monkeypatch.setattr(hub, "hf_whoami", lambda token: "ada")
    assert hub.login_hf_token(_Config(), "hf_abc").stored_in == "hf-login"
    assert (tmp_path / "token").read_text() == "hf_abc"


def test_login_honours_hf_token_path(monkeypatch, tmp_path):
    _no_shell_token(monkeypatch, tmp_path)
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "custom" / "tok"))
    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: None)
    monkeypatch.setattr(hub, "hf_whoami", lambda token: "ada")
    hub.login_hf_token(_Config(), "hf_abc")
    assert (tmp_path / "custom" / "tok").read_text() == "hf_abc"


def test_a_refused_token_is_kept_nowhere(monkeypatch, tmp_path):
    _no_shell_token(monkeypatch, tmp_path)
    store = _FakeStore(down=True)
    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: store)

    def refuse(token):
        raise TTError("refused", reason="model.login.token_invalid")

    monkeypatch.setattr(hub, "hf_whoami", refuse)
    with pytest.raises(TTError):
        hub.login_hf_token(_Config(), "hf_bad")
    assert not (tmp_path / "token").exists() and store.values == {}


def test_the_login_file_stays_owner_only_with_a_leftover_temp_file(monkeypatch, tmp_path):
    _no_shell_token(monkeypatch, tmp_path)
    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: None)
    monkeypatch.setattr(hub, "hf_whoami", lambda token: "ada")
    leftover = tmp_path / ".token.tmp"
    leftover.write_text("")
    leftover.chmod(0o644)
    hub.login_hf_token(_Config(), "hf_abc")
    assert (tmp_path / "token").stat().st_mode & 0o777 == 0o600


def test_the_login_file_is_not_written_through_a_planted_link(monkeypatch, tmp_path):
    _no_shell_token(monkeypatch, tmp_path)
    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: None)
    monkeypatch.setattr(hub, "hf_whoami", lambda token: "ada")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.write_text("")
    (tmp_path / ".token.tmp").symlink_to(elsewhere)
    hub.login_hf_token(_Config(), "hf_abc")
    assert elsewhere.read_text() == ""
    token_file = tmp_path / "token"
    assert not token_file.is_symlink() and token_file.read_text() == "hf_abc"


def test_a_login_file_that_cannot_be_written_is_a_clean_error(monkeypatch, tmp_path):
    _no_shell_token(monkeypatch, tmp_path)
    target = tmp_path / "custom"
    target.mkdir()  # HF_TOKEN_PATH names a directory
    monkeypatch.setenv("HF_TOKEN_PATH", str(target))
    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: None)
    monkeypatch.setattr(hub, "hf_whoami", lambda token: "ada")
    with pytest.raises(TTError) as err:
        hub.login_hf_token(_Config(), "hf_abc")
    assert err.value.reason == "model.login.not_kept"
    assert "hf_abc" not in str(err.value.what) + str(err.value.why)
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]  # no stray temp file


def test_the_store_error_is_reported_but_only_by_type_when_it_is_not_ours(monkeypatch, tmp_path):
    _no_shell_token(monkeypatch, tmp_path)
    monkeypatch.setattr(hub, "hf_whoami", lambda token: "ada")

    class Odd:
        def put(self, path, value):
            raise RuntimeError(f"text we can't vouch for: {value}")

    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: Odd())
    login = hub.login_hf_token(_Config(), "hf_abc")
    assert login.stored_in == "hf-login" and login.store_error == "RuntimeError"



# -- a fallback login is newer than whatever tt secrets still holds ------------------------
class _ConfigWithData(_Config):
    def __init__(self, data_dir):
        self.paths = type("P", (), {"data_dir": data_dir})()


def test_a_fallback_login_wins_over_an_older_token_in_tt_secrets(monkeypatch, tmp_path):
    """The store was down for the login, then came back with an older token."""
    _no_shell_token(monkeypatch, tmp_path)
    config = _ConfigWithData(tmp_path / "data")
    store = _FakeStore({hub.HF_TOKEN_SECRET: "hf_old"}, down=True)
    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: store)
    monkeypatch.setattr(hub, "hf_whoami", lambda token: "ada")
    assert hub.login_hf_token(config, "hf_new").stored_in == "hf-login"
    store.down = False
    assert hub.hf_token(config) == ("hf_new", "hf-login")


def test_a_fallback_login_wins_when_the_store_reads_but_will_not_write(monkeypatch, tmp_path):
    _no_shell_token(monkeypatch, tmp_path)
    config = _ConfigWithData(tmp_path / "data")
    store = _FakeStore({hub.HF_TOKEN_SECRET: "hf_old"})
    store.read_only = True
    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: store)
    monkeypatch.setattr(hub, "hf_whoami", lambda token: "ada")
    hub.login_hf_token(config, "hf_new")
    assert hub.hf_token(config) == ("hf_new", "hf-login")


def test_a_login_that_reaches_tt_secrets_removes_the_fallback_file(monkeypatch, tmp_path):
    _no_shell_token(monkeypatch, tmp_path)
    config = _ConfigWithData(tmp_path / "data")
    store = _FakeStore(down=True)
    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: store)
    monkeypatch.setattr(hub, "hf_whoami", lambda token: "ada")
    hub.login_hf_token(config, "hf_one")
    store.down = False
    login = hub.login_hf_token(config, "hf_two")
    assert login.stored_in == "tt-secrets" and login.removed_file == tmp_path / "token"
    assert not (tmp_path / "token").exists()
    assert hub.hf_token(config) == ("hf_two", "tt-secrets")


def test_a_login_file_rewritten_since_is_not_treated_as_tts(monkeypatch, tmp_path):
    """After the fallback, `hf auth login` rewrote the file: it is the user's now."""
    _no_shell_token(monkeypatch, tmp_path)
    config = _ConfigWithData(tmp_path / "data")
    store = _FakeStore({hub.HF_TOKEN_SECRET: "hf_old"}, down=True)
    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: store)
    monkeypatch.setattr(hub, "hf_whoami", lambda token: "ada")
    hub.login_hf_token(config, "hf_new")
    token_file = tmp_path / "token"
    token_file.write_text("hf_theirs")
    os.utime(token_file, ns=(1, 1))
    store.down = False
    assert hub.fallback_login_file(config) is None
    assert hub.hf_token(config) == ("hf_old", "tt-secrets")  # the order before any fallback
    assert hub.login_hf_token(config, "hf_newer").removed_file is None
    assert token_file.read_text() == "hf_theirs"
