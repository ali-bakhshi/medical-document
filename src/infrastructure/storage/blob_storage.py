"""
Azure Blob Storage implementation
"""
import logging
from typing import Optional, List
from azure.identity import DefaultAzureCredential
from azure.storage.blob import ContainerClient, BlobServiceClient

from .storage_interface import IStorageService
from ...domain.exceptions import InvalidDocumentException
from config.settings import get_settings

logger = logging.getLogger(__name__)


class AzureBlobStorage(IStorageService):
    """Azure Blob Storage implementation"""

    def __init__(self):
        settings = get_settings()
        self.credential = DefaultAzureCredential()
        self.account_url = settings.blob_storage_endpoint
        self.blob_service_client = BlobServiceClient(
            account_url=self.account_url,
            credential=self.credential
        )

    async def upload_file(
            self,
            container_name: str,
            file_name: str,
            data: bytes,
            metadata: dict = None  # ← MUST HAVE THIS
    ) -> bool:
        """Upload file to blob storage"""
        try:
            container_client = self.blob_service_client.get_container_client(
                container_name
            )
            blob_client = container_client.get_blob_client(file_name)
            blob_client.upload_blob(
                data,
                overwrite=True,
                metadata=metadata or {}  # ← MUST HAVE THIS
            )
            logger.info(f"Successfully uploaded {file_name} to {container_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to upload {file_name}: {e}")
            return False

    async def download_file(
            self,
            container_name: str,
            file_name: str
    ) -> bytes:
        """Download file from blob storage"""
        try:
            container_client = self.blob_service_client.get_container_client(
                container_name
            )
            blob_client = container_client.get_blob_client(file_name)
            return blob_client.download_blob().readall()
        except Exception as e:
            logger.error(f"Failed to download {file_name}: {e}")
            raise InvalidDocumentException(f"File not found: {file_name}")

    async def list_files(
            self,
            container_name: str,
            prefix: Optional[str] = None
    ) -> List[str]:
        """List files in container"""
        try:
            container_client = self.blob_service_client.get_container_client(
                container_name
            )
            blobs = container_client.list_blobs(name_starts_with=prefix)
            return [blob.name for blob in blobs]
        except Exception as e:
            logger.error(f"Failed to list files in {container_name}: {e}")
            return []

    async def file_exists(
            self,
            container_name: str,
            file_name: str
    ) -> bool:
        """Check if file exists"""
        try:
            container_client = self.blob_service_client.get_container_client(
                container_name
            )
            blob_client = container_client.get_blob_client(file_name)
            return blob_client.exists()
        except Exception as e:
            logger.error(f"Error checking file existence: {e}")
            return False

    # ← ADD THESE TWO METHODS
    async def get_blob_metadata(
            self,
            container_name: str,
            file_name: str
    ) -> dict:
        """Get blob metadata"""
        try:
            container_client = self.blob_service_client.get_container_client(
                container_name
            )
            blob_client = container_client.get_blob_client(file_name)

            properties = blob_client.get_blob_properties()
            return properties.metadata or {}

        except Exception as e:
            logger.error(f"Error getting metadata for {file_name}: {e}")
            return None

    async def set_blob_metadata(
            self,
            container_name: str,
            file_name: str,
            metadata: dict
    ) -> bool:
        """Set blob metadata"""
        try:
            container_client = self.blob_service_client.get_container_client(
                container_name
            )
            blob_client = container_client.get_blob_client(file_name)

            blob_client.set_blob_metadata(metadata)
            logger.info(f"✓ Set metadata for {file_name}")
            return True

        except Exception as e:
            logger.error(f"Failed to set metadata for {file_name}: {e}")
            return False