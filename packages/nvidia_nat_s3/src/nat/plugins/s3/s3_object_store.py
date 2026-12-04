# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import logging

from aiobotocore.session import get_session
from botocore.client import BaseClient
from botocore.exceptions import ClientError

from nat.data_models.object_store import KeyAlreadyExistsError
from nat.data_models.object_store import NoSuchKeyError
from nat.object_store.interfaces import ObjectStore
from nat.object_store.models import ObjectStoreItem

logger = logging.getLogger(__name__)


class S3ObjectStore(ObjectStore):
    """
    S3ObjectStore is an ObjectStore implementation that uses S3 as the underlying storage.
    """

    def __init__(self,
                 *,
                 bucket_name: str,
                 endpoint_url: str | None,
                 access_key: str | None,
                 secret_key: str | None,
                 region: str | None):
        """Configure the bucket and asynchronous S3 client session."""
        super().__init__()

        self.bucket_name = bucket_name
        self.session = get_session()
        self._client: BaseClient | None = None
        self._client_context = None
        self._transition_in_progress = False

        self._client_args: dict = {}
        if access_key and secret_key:
            self._client_args["aws_access_key_id"] = access_key
            self._client_args["aws_secret_access_key"] = secret_key
        if region:
            self._client_args["region_name"] = region
        if endpoint_url:
            self._client_args["endpoint_url"] = endpoint_url

    async def __aenter__(self) -> "S3ObjectStore":
        """Open the S3 client and create a missing bucket in its resolved region."""

        if self._client_context is not None:
            raise RuntimeError("Connection already established")

        client_context = self.session.create_client("s3", **self._client_args)
        if client_context is None:
            raise RuntimeError("Connection unable to be established")

        self._client_context = client_context
        self._transition_in_progress = True
        try:
            try:
                client = await client_context.__aenter__()
            except BaseException:
                self._client_context = None
                raise

            try:
                if client is None:
                    raise RuntimeError("Connection unable to be established")

                # Ensure the bucket exists
                try:
                    await client.head_bucket(Bucket=self.bucket_name)
                except ClientError as e:
                    if e.response['Error']['Code'] == '404':
                        create_args: dict = {"Bucket": self.bucket_name}
                        region = client.meta.region_name
                        if region not in ("us-east-1", "aws-global"):
                            create_args["CreateBucketConfiguration"] = {"LocationConstraint": region}
                        await client.create_bucket(**create_args)
                        logger.info("Created bucket %s", self.bucket_name)
            except BaseException as setup_error:
                # Keep the context and block re-entry if closing fails.
                try:
                    await client_context.__aexit__(None, None, None)
                except Exception as cleanup_error:
                    setup_error.__cause__ = cleanup_error
                else:
                    self._client_context = None
                raise

            self._client = client
            return self
        finally:
            self._transition_in_progress = False

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:

        if self._transition_in_progress:
            raise RuntimeError("Connection setup or cleanup in progress")

        if self._client_context is None:
            raise RuntimeError("Connection not established")

        self._transition_in_progress = True
        try:
            await self._client_context.__aexit__(None, None, None)
            self._client = None
            self._client_context = None
        finally:
            self._transition_in_progress = False

    async def put_object(self, key: str, item: ObjectStoreItem) -> None:

        if self._client is None:
            raise RuntimeError("Connection not established")

        put_args = {
            "Bucket": self.bucket_name,
            "Key": key,
            "Body": item.data,
        }
        if item.content_type:
            put_args["ContentType"] = item.content_type

        if item.metadata:
            put_args["Metadata"] = item.metadata

        try:
            await self._client.put_object(
                **put_args,
                IfNoneMatch='*'  # only succeed if the key does not already exist
            )
        except ClientError as e:
            http_status_code = e.response.get("ResponseMetadata", {}).get("HTTPStatusCode", None)
            if http_status_code == 412:
                raise KeyAlreadyExistsError(
                    key=key,
                    additional_message=f"S3 object {self.bucket_name}/{key} already exists",
                ) from e
            # Other errors — rethrow or handle accordingly
            raise

    async def upsert_object(self, key: str, item: ObjectStoreItem) -> None:

        if self._client is None:
            raise RuntimeError("Connection not established")

        put_args = {
            "Bucket": self.bucket_name,
            "Key": key,
            "Body": item.data,
        }
        if item.content_type:
            put_args["ContentType"] = item.content_type

        if item.metadata:
            put_args["Metadata"] = item.metadata

        await self._client.put_object(**put_args)

    async def get_object(self, key: str) -> ObjectStoreItem:
        if self._client is None:
            raise RuntimeError("Connection not established")

        try:
            response = await self._client.get_object(Bucket=self.bucket_name, Key=key)
            data = await response["Body"].read()
            return ObjectStoreItem(data=data, content_type=response['ContentType'], metadata=response['Metadata'])
        except ClientError as e:
            if e.response['Error']['Code'] == 'NoSuchKey':
                raise NoSuchKeyError(key=key, additional_message=str(e)) from e
            raise

    async def delete_object(self, key: str) -> None:
        if self._client is None:
            raise RuntimeError("Connection not established")

        try:
            await self._client.get_object(Bucket=self.bucket_name, Key=key)
        except ClientError as e:
            if e.response['Error']['Code'] == 'NoSuchKey':
                raise NoSuchKeyError(key=key, additional_message=str(e)) from e
            raise

        # On a versioned bucket a successful delete adds a delete marker, so DeleteMarker=True is not an error
        await self._client.delete_object(Bucket=self.bucket_name, Key=key)
