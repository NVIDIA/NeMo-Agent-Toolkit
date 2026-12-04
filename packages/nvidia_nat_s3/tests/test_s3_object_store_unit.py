# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
from unittest.mock import AsyncMock
from unittest.mock import patch

import pytest
from aiobotocore.stub import AioStubber
from botocore.exceptions import ClientError

from nat.data_models.object_store import NoSuchKeyError
from nat.plugins.s3.s3_object_store import S3ObjectStore


@pytest.mark.parametrize(
    "region, default_region, create_params",
    [
        ("us-east-1", "ap-southeast-2", {
            "Bucket": "test-bucket"
        }),
        ("eu-west-1",
         "ap-southeast-2", {
             "Bucket": "test-bucket", "CreateBucketConfiguration": {
                 "LocationConstraint": "eu-west-1"
             }
         }),
        (None,
         "ap-southeast-2", {
             "Bucket": "test-bucket", "CreateBucketConfiguration": {
                 "LocationConstraint": "ap-southeast-2"
             }
         }),
        (None, "us-east-1", {
            "Bucket": "test-bucket"
        }),
        ("aws-global", "ap-southeast-2", {
            "Bucket": "test-bucket"
        }),
        (None, "aws-global", {
            "Bucket": "test-bucket"
        }),
    ])
async def test_create_missing_bucket_in_client_region(monkeypatch, region, default_region, create_params):
    """Create missing buckets using explicit or SDK-default client regions."""
    monkeypatch.setenv("AWS_DEFAULT_REGION", default_region)
    store = S3ObjectStore(bucket_name="test-bucket",
                          endpoint_url=None,
                          access_key="testing",
                          secret_key="testing",
                          region=region)

    async with store.session.create_client("s3", **store._client_args) as client:
        stubber = AioStubber(client)
        stubber.add_client_error("head_bucket",
                                 service_error_code="404",
                                 http_status_code=404,
                                 expected_params={"Bucket": "test-bucket"})
        stubber.add_response("create_bucket", {}, create_params)
        client_context = AsyncMock()
        client_context.__aenter__.return_value = client

        with stubber, patch.object(store.session, "create_client", return_value=client_context):
            async with store as opened_store:
                assert opened_store is store
            stubber.assert_no_pending_responses()

        client_context.__aexit__.assert_awaited_once()


async def test_existing_bucket_is_not_created():
    """Leave an existing bucket unchanged and close the client context."""
    store = S3ObjectStore(bucket_name="test-bucket",
                          endpoint_url=None,
                          access_key="testing",
                          secret_key="testing",
                          region="eu-west-1")

    async with store.session.create_client("s3", **store._client_args) as client:
        stubber = AioStubber(client)
        stubber.add_response("head_bucket", {}, {"Bucket": "test-bucket"})
        client_context = AsyncMock()
        client_context.__aenter__.return_value = client

        with stubber, patch.object(store.session, "create_client", return_value=client_context):
            async with store:
                pass
            stubber.assert_no_pending_responses()

        client_context.__aexit__.assert_awaited_once()


async def test_failed_bucket_creation_closes_client_and_allows_retry():
    """Release the client after a bucket setup error so the store can be reused."""
    store = S3ObjectStore(bucket_name="test-bucket",
                          endpoint_url=None,
                          access_key="testing",
                          secret_key="testing",
                          region="us-east-1")
    bucket_params = {"Bucket": "test-bucket"}

    async with store.session.create_client("s3", **store._client_args) as client:
        stubber = AioStubber(client)
        stubber.add_client_error("head_bucket",
                                 service_error_code="404",
                                 http_status_code=404,
                                 expected_params=bucket_params)
        stubber.add_client_error("create_bucket",
                                 service_error_code="AccessDenied",
                                 http_status_code=403,
                                 expected_params=bucket_params)
        stubber.add_response("head_bucket", {}, bucket_params)
        failed_context = AsyncMock()
        retry_context = AsyncMock()
        failed_context.__aenter__.return_value = client
        retry_context.__aenter__.return_value = client

        with stubber, patch.object(store.session, "create_client", side_effect=[failed_context, retry_context]):
            with pytest.raises(ClientError, match="AccessDenied"):
                async with store:
                    pytest.fail("Bucket setup should fail")

            failed_context.__aexit__.assert_awaited_once()
            with pytest.raises(RuntimeError, match="Connection not established"):
                await store.get_object("test-key")

            async with store as reopened_store:
                assert reopened_store is store
            retry_context.__aexit__.assert_awaited_once()
            stubber.assert_no_pending_responses()


@pytest.mark.parametrize("cleanup_error", [RuntimeError, asyncio.CancelledError])
async def test_failed_startup_cleanup_blocks_retry(cleanup_error: type[BaseException]) -> None:
    """Keep the first client until its cleanup succeeds."""
    store = S3ObjectStore(bucket_name="test-bucket",
                          endpoint_url=None,
                          access_key="testing",
                          secret_key="testing",
                          region="us-east-1")
    failed_context = AsyncMock()
    setup_failure = RuntimeError("Bucket setup failed")
    cleanup_failure = cleanup_error("SDK client cleanup failed")
    failed_context.__aenter__.return_value.head_bucket.side_effect = setup_failure
    failed_context.__aexit__.side_effect = [cleanup_failure, None]
    retry_context = AsyncMock()
    expected_error = cleanup_failure if isinstance(cleanup_failure, asyncio.CancelledError) else setup_failure

    with patch.object(store.session, "create_client", side_effect=[failed_context, retry_context]) as create_client:
        with pytest.raises(type(expected_error), match=str(expected_error)):
            async with store:
                pytest.fail("Bucket setup should fail")

        with pytest.raises(RuntimeError, match="Connection already established"):
            async with store:
                pytest.fail("The previous client still needs cleanup")
        create_client.assert_called_once()

        await store.__aexit__(None, None, None)
        assert failed_context.__aexit__.await_count == 2

        async with store as reopened_store:
            assert reopened_store is store
        retry_context.__aexit__.assert_awaited_once()


async def test_startup_cancellation_survives_client_cleanup_error() -> None:
    """Keep startup cancelled and retain the client when its close fails."""
    store = S3ObjectStore(bucket_name="test-bucket",
                          endpoint_url=None,
                          access_key="testing",
                          secret_key="testing",
                          region="us-east-1")
    setup_started = asyncio.Event()
    cleanup_error = RuntimeError("SDK client cleanup failed")
    client_context = AsyncMock()
    client_context.__aexit__.side_effect = [cleanup_error, None]

    async def pause_bucket_setup(**kwargs):
        setup_started.set()
        await asyncio.Future()

    client_context.__aenter__.return_value.head_bucket.side_effect = pause_bucket_setup

    with patch.object(store.session, "create_client", return_value=client_context) as create_client:
        startup = asyncio.create_task(store.__aenter__())
        try:
            await asyncio.wait_for(setup_started.wait(), timeout=2)
            startup.cancel("Bucket setup cancelled")
            with pytest.raises(asyncio.CancelledError, match="Bucket setup cancelled") as cancelled:
                await startup
        finally:
            if not startup.done():
                startup.cancel()
                await asyncio.gather(startup, return_exceptions=True)

        assert startup.cancelled()
        assert cancelled.value.__cause__ is cleanup_error
        with pytest.raises(RuntimeError, match="Connection already established"):
            await store.__aenter__()
        create_client.assert_called_once()

        await store.__aexit__(None, None, None)
        assert client_context.__aexit__.await_count == 2


async def test_failed_sdk_client_entry_allows_retry():
    """Reset the store when the SDK context could not be entered."""
    store = S3ObjectStore(bucket_name="test-bucket",
                          endpoint_url=None,
                          access_key="testing",
                          secret_key="testing",
                          region="us-east-1")
    failed_context = AsyncMock()
    failed_context.__aenter__.side_effect = RuntimeError("SDK client initialization failed")
    retry_context = AsyncMock()

    with patch.object(store.session, "create_client", side_effect=[failed_context, retry_context]):
        with pytest.raises(RuntimeError, match="SDK client initialization failed"):
            async with store:
                pytest.fail("SDK client entry should fail")

        failed_context.__aexit__.assert_not_awaited()
        async with store as reopened_store:
            assert reopened_store is store
        retry_context.__aexit__.assert_awaited_once()


@pytest.mark.parametrize("during_startup", [True, False], ids=["startup", "cleanup"])
async def test_exit_rejects_overlapping_connection_transition(during_startup: bool) -> None:
    """Prevent one lifecycle operation from clearing another's client."""
    store = S3ObjectStore(bucket_name="test-bucket",
                          endpoint_url=None,
                          access_key="testing",
                          secret_key="testing",
                          region="us-east-1")
    client_context = AsyncMock()
    started = asyncio.Event()
    resume = asyncio.Event()

    async def pause_transition(*args, **kwargs):
        if not started.is_set():
            started.set()
            await resume.wait()

    with patch.object(store.session, "create_client", return_value=client_context):
        if during_startup:
            client_context.__aenter__.return_value.head_bucket.side_effect = pause_transition
            transition = asyncio.create_task(store.__aenter__())
        else:
            await store.__aenter__()
            client_context.__aexit__.side_effect = pause_transition
            transition = asyncio.create_task(store.__aexit__(None, None, None))

        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            with pytest.raises(RuntimeError, match="Connection setup or cleanup in progress"):
                await store.__aexit__(None, None, None)
        finally:
            resume.set()
            await transition

        if during_startup:
            await store.__aexit__(None, None, None)

    client_context.__aexit__.assert_awaited_once()


async def test_delete_object_in_versioned_bucket_succeeds():
    """A delete marker in the response means a versioned bucket deleted the existing object."""
    store = S3ObjectStore(bucket_name="test-bucket",
                          endpoint_url=None,
                          access_key="testing",
                          secret_key="testing",
                          region="eu-west-1")
    object_params = {"Bucket": "test-bucket", "Key": "test-key"}

    async with store.session.create_client("s3", **store._client_args) as client:
        stubber = AioStubber(client)
        stubber.add_response("head_bucket", {}, {"Bucket": "test-bucket"})
        stubber.add_response("get_object", {"ContentType": "text/plain"}, object_params)
        stubber.add_response("delete_object", {"DeleteMarker": True, "VersionId": "version-1"}, object_params)
        client_context = AsyncMock()
        client_context.__aenter__.return_value = client

        with stubber, patch.object(store.session, "create_client", return_value=client_context):
            async with store:
                await store.delete_object("test-key")
            stubber.assert_no_pending_responses()


async def test_delete_missing_object_raises_no_such_key():
    """Deleting a key that does not exist still raises NoSuchKeyError without sending a delete."""
    store = S3ObjectStore(bucket_name="test-bucket",
                          endpoint_url=None,
                          access_key="testing",
                          secret_key="testing",
                          region="eu-west-1")

    async with store.session.create_client("s3", **store._client_args) as client:
        stubber = AioStubber(client)
        stubber.add_response("head_bucket", {}, {"Bucket": "test-bucket"})
        stubber.add_client_error("get_object",
                                 service_error_code="NoSuchKey",
                                 http_status_code=404,
                                 expected_params={
                                     "Bucket": "test-bucket", "Key": "test-key"
                                 })
        client_context = AsyncMock()
        client_context.__aenter__.return_value = client

        with stubber, patch.object(store.session, "create_client", return_value=client_context):
            async with store:
                with pytest.raises(NoSuchKeyError):
                    await store.delete_object("test-key")
            stubber.assert_no_pending_responses()
