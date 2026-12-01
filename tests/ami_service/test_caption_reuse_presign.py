"""CaptionReuseStore.presigned_url: minio-py API + public endpoint signing."""

from __future__ import annotations

from datetime import timedelta

from minio import Minio

from raganything.caption_reuse import CaptionReuseStore


class FakeMinio:
    def __init__(self):
        self.calls = []

    def presigned_get_object(self, bucket, key, expires):
        self.calls.append((bucket, key, expires))
        return "http://internal/signed"


def test_presigned_url_uses_presigned_get_object_with_timedelta(monkeypatch):
    monkeypatch.delenv("MINIO_PUBLIC_ENDPOINT", raising=False)
    client = FakeMinio()
    store = CaptionReuseStore(
        endpoint="e", access_key="a", secret_key="s", bucket="bkt-test", client=client
    )
    assert store.presigned_url("k.png", expires_s=60) == "http://internal/signed"
    assert client.calls == [("bkt-test", "k.png", timedelta(seconds=60))]


def test_presigned_url_uses_public_endpoint_when_set(monkeypatch):
    monkeypatch.setenv("MINIO_PUBLIC_ENDPOINT", "10.170.100.221:9000")
    store = CaptionReuseStore(
        endpoint="e", access_key="a", secret_key="s", bucket="bkt-test", client=FakeMinio()
    )
    url = store.presigned_url("rag-assets/d/k.png", expires_s=60)
    assert url.startswith("http://10.170.100.221:9000/bkt-test/rag-assets/d/k.png?")
    assert "X-Amz-Signature=" in url
    assert isinstance(store._public_client, Minio)
