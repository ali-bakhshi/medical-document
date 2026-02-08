"""
Replace your storage_interface.py with this version
OR add these two abstract methods to your existing interface
"""
from abc import ABC, abstractmethod
from typing import Optional, List


class IStorageService(ABC):
    """Interface for blob storage operations"""

    @abstractmethod
    async def upload_file(
            self,
            container_name: str,
            file_name: str,
            data: bytes
    ) -> bool:
        """Upload file to storage"""
        pass

    @abstractmethod
    async def download_file(
            self,
            container_name: str,
            file_name: str
    ) -> bytes:
        """Download file from storage"""
        pass

    @abstractmethod
    async def list_files(
            self,
            container_name: str,
            prefix: Optional[str] = None
    ) -> List[str]:
        """List files in container"""
        pass

    @abstractmethod
    async def file_exists(
            self,
            container_name: str,
            file_name: str
    ) -> bool:
        """Check if file exists"""
        pass

    @abstractmethod
    async def get_blob_metadata(
            self,
            container_name: str,
            file_name: str
    ) -> Optional[dict]:
        """
        Get blob metadata

        Returns:
            Metadata dict or None if blob doesn't exist
        """
        pass

    @abstractmethod
    async def set_blob_metadata(
            self,
            container_name: str,
            file_name: str,
            metadata: dict
    ) -> bool:
        """
        Set blob metadata

        Returns:
            True if successful, False otherwise
        """
        pass