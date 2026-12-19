import subprocess
from pathlib import Path


class S3Sync:
    @staticmethod
    def _sync(folder: str | Path, url: str, *, download: bool = False):
        if not url.startswith("s3://") or not url[5:].strip("/"):
            raise ValueError("Expected an S3 bucket URL")
        paths = [url, str(folder)] if download else [str(folder), url]
        subprocess.run(["aws", "s3", "sync", *paths], check=True)

    def sync_folder_to_s3(self, folder, aws_bucket_url):
        self._sync(folder, aws_bucket_url)

    def sync_folder_from_s3(self, aws_bucket_url, folder):
        self._sync(folder, aws_bucket_url, download=True)
