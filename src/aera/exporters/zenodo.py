"""Deposit a dataset on Zenodo to get a citable DOI.

Follows Zenodo's documented deposit flow (https://developers.zenodo.org):
create a draft, upload files to its bucket, set metadata, and, only when asked,
publish. Publishing is permanent: a published record and its DOI cannot be
deleted, so drafts are the default and the sandbox is the default server.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import requests

from aera import __version__

PRODUCTION = "https://zenodo.org"
SANDBOX = "https://sandbox.zenodo.org"


class ZenodoError(RuntimeError):
    pass


@dataclass
class Deposit:
    id: int
    url: str
    doi: str | None
    published: bool
    sandbox: bool


def dataset_metadata(
    title: str,
    description: str,
    creators: Iterable[dict],
    keywords: Iterable[str] = (),
    license: str = "cc-by-4.0",
    version: str = "1.0.0",
    related_identifiers: Iterable[dict] = (),
) -> dict:
    """Zenodo metadata for a dataset.

    ``creators`` are dicts with ``name`` as "Family name, Given names" and optional
    ``affiliation`` and ``orcid``.
    """
    creators = list(creators)
    if not creators:
        raise ValueError("Zenodo needs at least one creator")
    metadata = {
        "upload_type": "dataset",
        "title": title,
        "description": description,
        "creators": creators,
        "access_right": "open",
        "license": license,
        "version": version,
        "keywords": list(keywords),
        "prereserve_doi": True,
    }
    related = list(related_identifiers)
    if related:
        metadata["related_identifiers"] = related
    return metadata


class ZenodoClient:
    def __init__(self, token: str, sandbox: bool = True, timeout: float = 120.0):
        if not token:
            raise ZenodoError(
                "No Zenodo token. Create one with the deposit:write and deposit:actions "
                "scopes and set ZENODO_TOKEN. The sandbox needs its own account and token."
            )
        self.sandbox = sandbox
        self.base = SANDBOX if sandbox else PRODUCTION
        self.timeout = timeout
        self._http = requests.Session()
        self._http.headers.update(
            {
                "Authorization": f"Bearer {token}",
                "User-Agent": f"aera/{__version__} (+https://github.com/mirkahol/AERA)",
            }
        )

    def _call(self, method: str, url: str, **kwargs) -> dict:
        response = self._http.request(method, url, timeout=self.timeout, **kwargs)
        if not response.ok:
            raise ZenodoError(
                f"Zenodo {method} {url} failed: {response.status_code} {response.text[:500]}"
            )
        return response.json() if response.content else {}

    def create_draft(self, metadata: dict) -> dict:
        return self._call(
            "POST", f"{self.base}/api/deposit/depositions", json={"metadata": metadata}
        )

    def upload(self, deposition: dict, path: str | Path) -> dict:
        path = Path(path)
        with open(path, "rb") as fh:
            return self._call("PUT", f"{deposition['links']['bucket']}/{path.name}", data=fh)

    def publish(self, deposition: dict) -> dict:
        return self._call(
            "POST", f"{self.base}/api/deposit/depositions/{deposition['id']}/actions/publish"
        )

    def deposit(
        self, files: Iterable[str | Path], metadata: dict, publish: bool = False
    ) -> Deposit:
        """Create a draft holding ``files``; publish it only if ``publish`` is true."""
        files = [Path(f) for f in files]
        missing = [str(f) for f in files if not f.is_file()]
        if missing:
            raise ZenodoError(f"files not found: {', '.join(missing)}")
        draft = self.create_draft(metadata)
        for path in files:
            self.upload(draft, path)
        record = self.publish(draft) if publish else draft
        reserved = (draft.get("metadata", {}).get("prereserve_doi") or {}).get("doi")
        links = record.get("links", {})
        return Deposit(
            id=draft["id"],
            url=links.get("record_html" if publish else "html") or links.get("html", ""),
            doi=record.get("doi") or reserved,
            published=publish,
            sandbox=self.sandbox,
        )
