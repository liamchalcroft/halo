"""Pull chosen paths of a public container image without Docker: anonymous registry token, digest-checked layer blobs,
and a top-down merge of the layers that honours whiteouts, as `docker export` would flatten them. Standard library
only, so it runs in any image with Python.
"""

import concurrent.futures
import hashlib
import json
import logging
import pathlib
import re
import shutil
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request

logger = logging.getLogger(__name__)

MANIFEST_TYPES = (
    "application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, "
    "application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json"
)
WHITEOUT = ".wh."
OPAQUE = ".wh..wh..opq"
PULL_ATTEMPTS = 6


def _split_ref(image: str) -> tuple[str, str, str]:
    registry, _, rest = image.partition("/")
    repo, _, tag = rest.rpartition(":") if ":" in rest.rsplit("/", 1)[-1] else (rest, "", "latest")
    return registry, repo, tag


def _anonymous_token(challenge: str) -> str:
    fields = dict(re.findall(r'(\w+)="([^"]*)"', challenge))
    query = urllib.parse.urlencode({k: v for k, v in fields.items() if k in ("service", "scope")})
    reply = json.load(urllib.request.urlopen(f"{fields['realm']}?{query}", timeout=60))
    return reply.get("token") or reply["access_token"]


def _get(url: str, token: str, accept: str = ""):
    """GET with the pull token, backing off on 429 and 5xx (anonymous ECR Public pulls are rate limited per IP)."""
    for attempt in range(PULL_ATTEMPTS):
        req = urllib.request.Request(url, headers={"Accept": accept} if accept else {})
        # Unredirected: blob GETs redirect to a pre-signed store URL that refuses a second auth mechanism.
        req.add_unredirected_header("Authorization", f"Bearer {token}")
        try:
            return urllib.request.urlopen(req, timeout=300)
        except urllib.error.HTTPError as err:
            if (err.code != 429 and err.code < 500) or attempt == PULL_ATTEMPTS - 1:
                raise
            time.sleep(2**attempt)


def _registry_token(manifest_url: str) -> str:
    """A pull token from the registry's 401 challenge (which names the realm and scope), or "" when it needs none."""
    try:
        urllib.request.urlopen(urllib.request.Request(manifest_url, method="HEAD"), timeout=60)
    except urllib.error.HTTPError as err:
        if err.code == 401:
            return _anonymous_token(err.headers["WWW-Authenticate"])
        raise
    return ""


def resolve_layers(image: str, platform: str = "linux/amd64") -> tuple[str, str, list[dict]]:
    """``(base_url, token, layers)`` for ``image``: each layer's descriptor, lowest first."""
    registry, repo, tag = _split_ref(image)
    base = f"https://{registry}/v2/{repo}"
    token = _registry_token(f"{base}/manifests/{tag}")
    manifest = json.load(_get(f"{base}/manifests/{tag}", token, MANIFEST_TYPES))
    if "manifests" in manifest:
        os_name, arch = platform.split("/")
        digest = next(
            m["digest"]
            for m in manifest["manifests"]
            if m.get("platform", {}).get("os") == os_name and m["platform"].get("architecture") == arch
        )
        manifest = json.load(_get(f"{base}/manifests/{digest}", token, MANIFEST_TYPES))
    return base, token, manifest["layers"]


def _download(base: str, token: str, layer: dict, dest: pathlib.Path) -> pathlib.Path:
    algo, hexdigest = layer["digest"].split(":")
    path = dest / f"{hexdigest}.tar.gz"
    sha = hashlib.new(algo)
    with _get(f"{base}/blobs/{layer['digest']}", token) as reply, path.open("wb") as fh:
        while chunk := reply.read(1 << 22):
            sha.update(chunk)
            fh.write(chunk)
    if sha.hexdigest() != hexdigest:
        raise ValueError(f"layer {layer['digest']} downloaded with digest {sha.hexdigest()}: a corrupt transfer")
    return path


def _under(name: str, prefixes: tuple[str, ...]) -> bool:
    return any(name == p or name.startswith(p + "/") for p in prefixes)


def _hidden(name: str, shadows: tuple[set[str], ...], opaque: set[str]) -> bool:
    """``name`` is masked by a higher layer: it or an ancestor was whited out or written as a non-directory, or an
    ancestor was made opaque."""
    parts = name.split("/")
    ancestors = ["/".join(parts[:i]) for i in range(1, len(parts))]
    return any(name in s or any(a in s for a in ancestors) for s in shadows) or any(a in opaque for a in ancestors)


def extract_layers(layers: list[pathlib.Path], dest: pathlib.Path, prefixes: tuple[str, ...]) -> int:
    """Write the merged content of gzip tar ``layers`` (lowest first) under ``prefixes`` (paths relative to the image
    root, no leading slash) into ``dest``; returns the number of entries written. Walks the layers top-down: an entry
    an upper layer already wrote, deleted (``.wh.<name>``) or hid (``.wh..wh..opq`` on a parent) is skipped. A hard
    link is made to its target when that target came from the same layer, and otherwise written as a copy of the
    target's bytes in this layer."""
    written: set[str] = set()
    gone: set[str] = set()
    opaque: set[str] = set()
    for layer in reversed(layers):
        layer_written: set[str] = set()
        layer_gone: set[str] = set()
        layer_opaque: set[str] = set()
        with tarfile.open(layer, "r:gz") as tar:
            for member in tar:
                name = member.name.removeprefix("./").rstrip("/")
                parent, _, base = name.rpartition("/")
                if base == OPAQUE:
                    layer_opaque.add(parent)
                    continue
                if base.startswith(WHITEOUT):
                    layer_gone.add(f"{parent}/{base.removeprefix(WHITEOUT)}".lstrip("/"))
                    continue
                if not _under(name, prefixes) or _hidden(name, (written, gone), opaque):
                    continue
                if member.isdir():
                    (dest / name).mkdir(parents=True, exist_ok=True)
                    continue
                if member.islnk() and member.linkname.removeprefix("./") not in layer_written:
                    target = tar.getmember(member.linkname)
                    (dest / name).parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(target) as src, (dest / name).open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    (dest / name).chmod(target.mode)
                else:
                    member.name = name
                    member.linkname = member.linkname.removeprefix("./")
                    tar.extract(member, dest, filter="fully_trusted")
                layer_written.add(name)
        written |= layer_written
        gone |= layer_gone
        opaque |= layer_opaque
    return len(written)


def pull_paths(image: str, dest: pathlib.Path, prefixes: tuple[str, ...], workers: int = 16) -> int:
    """Download ``image``'s layers in parallel into ``dest``/.layers, merge ``prefixes`` into ``dest``, delete the blobs."""
    base, token, layers = resolve_layers(image)
    blobs = dest / ".layers"
    blobs.mkdir(parents=True, exist_ok=True)
    logger.info("%s: %d layers, %.2f GB compressed", image, len(layers), sum(x["size"] for x in layers) / 1e9)
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        paths = list(pool.map(lambda layer: _download(base, token, layer, blobs), layers))
    count = extract_layers(paths, dest, prefixes)
    shutil.rmtree(blobs)
    logger.info("%s: %d entries under %s", image, count, ", ".join(prefixes))
    return count
