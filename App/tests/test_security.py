import hashlib

import pytest

from App.security.auth import ApiKeyAuthenticator, extract_api_key
from App.security.rate_limit import TokenBucketLimiter


class TestApiKeyAuthenticator:
    def test_plain_key(self):
        auth = ApiKeyAuthenticator(["s3cret"])
        assert auth.authenticate("s3cret").startswith("key-")
        assert auth.authenticate("wrong") is None

    def test_named_key_returns_name(self):
        assert ApiKeyAuthenticator(["web:abc123"]).authenticate("abc123") == "web"

    def test_hashed_key(self):
        digest = hashlib.sha256(b"topsecret").hexdigest()
        auth = ApiKeyAuthenticator([f"backend:sha256:{digest}"])
        assert auth.authenticate("topsecret") == "backend"
        assert auth.authenticate("topsecre") is None

    def test_anonymous_hashed_key(self):
        digest = hashlib.sha256(b"k").hexdigest()
        assert ApiKeyAuthenticator([f"sha256:{digest}"]).authenticate("k") is not None

    def test_bad_hash_rejected_at_startup(self):
        with pytest.raises(ValueError):
            ApiKeyAuthenticator(["sha256:nothex"])

    def test_multiple_keys_and_blank_entries(self):
        auth = ApiKeyAuthenticator(["a:one", "", "  ", "b:two"])
        assert auth.authenticate("one") == "a" and auth.authenticate("two") == "b"

    def test_empty_config_authenticates_nobody(self):
        auth = ApiKeyAuthenticator([])
        assert not auth.configured
        assert auth.authenticate("anything") is None
        assert auth.authenticate(None) is None
        assert auth.authenticate("") is None

    def test_key_containing_colon_without_valid_name_is_kept_whole(self):
        assert ApiKeyAuthenticator(["has space:key"]).authenticate("has space:key") is not None


class TestExtractApiKey:
    def test_x_api_key(self):
        assert extract_api_key({"X-API-Key": " k1 "}) == "k1"

    def test_bearer_case_insensitive(self):
        assert extract_api_key({"authorization": "bearer tok"}) == "tok"

    def test_x_api_key_wins(self):
        assert extract_api_key({"x-api-key": "a", "Authorization": "Bearer b"}) == "a"

    def test_none(self):
        assert extract_api_key({}) is None
        assert extract_api_key({"Authorization": "Basic abc"}) is None
        assert extract_api_key({"Authorization": "Bearer "}) is None


class TestTokenBucket:
    def make(self, per_minute=60, burst=3, max_clients=100):
        self.now = 1000.0
        return TokenBucketLimiter(per_minute, burst, max_clients, clock=lambda: self.now)

    def test_burst_then_reject_with_retry_after(self):
        lim = self.make()
        assert [lim.check("c")[0] for _ in range(3)] == [True, True, True]
        allowed, retry = lim.check("c")
        assert allowed is False and 0 < retry <= 1.0

    def test_refills_over_time(self):
        lim = self.make()
        for _ in range(3):
            lim.check("c")
        assert lim.check("c")[0] is False
        self.now += 1.0  # 60/min = 1 token per second
        assert lim.check("c")[0] is True
        assert lim.check("c")[0] is False

    def test_never_exceeds_burst(self):
        lim = self.make()
        self.now += 3600
        assert [lim.check("c")[0] for _ in range(4)] == [True, True, True, False]

    def test_clients_are_independent(self):
        lim = self.make()
        for _ in range(3):
            lim.check("a")
        assert lim.check("a")[0] is False
        assert lim.check("b")[0] is True

    def test_client_table_is_bounded(self):
        lim = self.make(max_clients=5)
        for i in range(50):
            lim.check(f"ip-{i}")
        assert len(lim) == 5

    def test_invalid_config(self):
        with pytest.raises(ValueError):
            TokenBucketLimiter(0, 1)
