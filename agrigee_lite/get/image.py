import asyncio
import logging
from typing import Any, cast

import aiohttp
import ee
import numpy as np
import pandas as pd
from shapely import MultiPolygon, Point, Polygon
from tenacity import AsyncRetrying, RetryError, stop_after_attempt, wait_exponential
from tqdm.std import tqdm

from agrigee_lite._geo_compat import transform_geometry
from agrigee_lite.cache import storage
from agrigee_lite.config import (
    AIOHTTP_CONNECTOR_LIMIT,
    AIOHTTP_TIMEOUT_SECONDS,
    ASYNC_MAX_PARALLEL_DOWNLOADS,
    ASYNC_MAX_RETRIES_PER_CHUNK,
)
from agrigee_lite.ee_priority import EE_FETCH_GATE
from agrigee_lite.ee_utils import ee_img_to_numpy
from agrigee_lite.misc import create_dict_hash
from agrigee_lite.sat.abstract_satellite import AbstractSatellite, SingleImageSatellite

logger = logging.getLogger(__name__)


def _images_cache_metadata_dict(
    satellite: AbstractSatellite,
    start_date: str,
    end_date: str,
    centroid_x: float,
    centroid_y: float,
    invalid_images_threshold: float,
    image_indices: list[int] | None,
    max_retries_per_chunk: int,
    crs: str | None,
    scale: float | None = None,
    dimensions: int | str | None = None,
) -> dict[str, Any]:
    """Reproduce the dict that ``log_dict_function_call_summary`` would capture when
    called from inside ``download_multiple_images_async``, so hashes stay stable.
    """
    inner: dict[str, str] = {
        "invalid_images_threshold": str(invalid_images_threshold),
        "image_indices": str(image_indices),
        "max_retries_per_chunk": str(max_retries_per_chunk),
        "crs": str(crs),
    }
    if scale is not None:
        inner["scale"] = str(float(scale))
    if dimensions is not None:
        inner["dimensions"] = str(dimensions)
    metadata_dict: dict[str, Any] = {"download_multiple_images_async": inner}
    metadata_dict |= satellite.log_dict()
    metadata_dict["start_date"] = start_date
    metadata_dict["end_date"] = end_date
    metadata_dict["centroid_x"] = centroid_x
    metadata_dict["centroid_y"] = centroid_y
    return metadata_dict


def _compute_images_cache_hash(
    satellite: AbstractSatellite,
    start_date: str,
    end_date: str,
    centroid_x: float,
    centroid_y: float,
    invalid_images_threshold: float,
    image_indices: list[int] | None,
    max_retries_per_chunk: int,
    crs: str | None,
    scale: float | None = None,
    dimensions: int | str | None = None,
) -> str:
    return create_dict_hash(
        _images_cache_metadata_dict(
            satellite=satellite,
            start_date=start_date,
            end_date=end_date,
            centroid_x=centroid_x,
            centroid_y=centroid_y,
            invalid_images_threshold=invalid_images_threshold,
            image_indices=image_indices,
            max_retries_per_chunk=max_retries_per_chunk,
            crs=crs,
            scale=scale,
            dimensions=dimensions,
        )
    )


def _compute_images_cache_dir(
    satellite: AbstractSatellite,
    start_date: str,
    end_date: str,
    centroid_x: float,
    centroid_y: float,
    invalid_images_threshold: float,
    image_indices: list[int] | None,
    max_retries_per_chunk: int,
    crs: str | None,
    scale: float | None = None,
    dimensions: int | str | None = None,
) -> str:
    """Compute the deterministic cache directory for a set of image download params.

    Returns a local filesystem path (default) or an ``s3://...`` URI when the
    S3 cache backend is active (``AGRIGEE_S3_BUCKET`` set — see
    :mod:`agrigee_lite.cache.storage`).
    """
    cache_hash = _compute_images_cache_hash(
        satellite=satellite,
        start_date=start_date,
        end_date=end_date,
        centroid_x=centroid_x,
        centroid_y=centroid_y,
        invalid_images_threshold=invalid_images_threshold,
        image_indices=image_indices,
        max_retries_per_chunk=max_retries_per_chunk,
        crs=crs,
        scale=scale,
        dimensions=dimensions,
    )
    return storage.path("images", cache_hash)


def _as_date_str(value: pd.Timestamp | str) -> str:
    return str(value)[:10]


def download_multiple_images(
    geometry: Polygon | MultiPolygon,
    start_date: pd.Timestamp | str,
    end_date: pd.Timestamp | str,
    satellite: AbstractSatellite,
    invalid_images_threshold: float = 0.5,
    max_parallel_downloads: int = ASYNC_MAX_PARALLEL_DOWNLOADS,
    force_redownload: bool = False,
    image_indices: list[int] | None = None,
    max_retries_per_chunk: int = ASYNC_MAX_RETRIES_PER_CHUNK,
    crs: str | None = None,
    scale: float | None = None,
    dimensions: int | str | None = None,
) -> list[str]:
    """Download raw satellite images (as GeoTIFF ZIPs) for a geometry and date range.

    Each image is saved as a ``.zip`` file in
    ``~/.cache/agrigee_lite/images/<hash>/`` (or under an S3 bucket instead,
    when ``AGRIGEE_S3_BUCKET`` is set — see :mod:`agrigee_lite.cache.storage`),
    where the hash encodes all relevant parameters so cached results are
    reused automatically on subsequent calls.

    Parameters
    ----------
    geometry : Polygon or MultiPolygon
        Area of interest.
    start_date : pd.Timestamp or str
        Start of the date range (ISO-8601 or ``YYYY-MM-DD``).
    end_date : pd.Timestamp or str
        End of the date range (inclusive).
    satellite : AbstractSatellite
        Satellite configuration, e.g. ``Sentinel2(bands={"red", "nir"})``.
    invalid_images_threshold : float, default 0.5
        Fraction of the maximum valid-pixel count used as a quality filter.
        Images with fewer valid pixels than
        ``max_valid_pixels * invalid_images_threshold`` are excluded.
        Set to 0.0 to keep all images regardless of cloud cover.
    max_parallel_downloads : int, default 40
        Maximum simultaneous downloads.
    force_redownload : bool, default False
        Delete cached ZIPs and re-download from scratch.
    image_indices : list of int or None, optional
        If given, only download the images at these positions in the
        (filtered, sorted) collection.  Useful for previewing a subset
        without downloading everything.
    max_retries_per_chunk : int, default 5
        Maximum retry attempts per image download.
    scale : float or None, optional
        Resolution in meters/pixel passed to ``getDownloadURL``.  When set,
        Earth Engine resamples the output to this scale before download.
        Mutually exclusive with ``dimensions``; if both are provided,
        ``scale`` takes precedence.  Defaults to ``None`` (native scale).
    dimensions : int or str or None, optional
        Target output size passed to ``getDownloadURL``, e.g. ``512`` or
        ``"512x512"``.  Ignored when ``scale`` is also provided.  Defaults
        to ``None`` (native scale).

    Returns
    -------
    list of str
        Dates of the downloaded images in ``YYYY-MM-DD`` format, in the same
        order as the files on disk.
    """

    start_date_str = _as_date_str(start_date)
    end_date_str = _as_date_str(end_date)

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            download_multiple_images_async(
                geometry=geometry,
                start_date=start_date_str,
                end_date=end_date_str,
                satellite=satellite,
                invalid_images_threshold=invalid_images_threshold,
                max_parallel_downloads=max_parallel_downloads,
                force_redownload=force_redownload,
                image_indices=image_indices,
                max_retries_per_chunk=max_retries_per_chunk,
                crs=crs,
                scale=scale,
                dimensions=dimensions,
            )
        )

    raise RuntimeError(
        "download_multiple_images cannot run inside an active event loop. Use download_multiple_images_async instead."
    )


def download_single_image(
    geometry: Polygon | MultiPolygon | Point,
    satellite: SingleImageSatellite,
    crs: str | None = None,
) -> np.ndarray:
    """
    Download a single satellite image for a given geometry.

    Parameters
    ----------
    geometry : Polygon, MultiPolygon, or Point
        The area or point of interest for image extraction.
    satellite : SingleImageSatellite
        The satellite configuration object for single image extraction.

    Returns
    -------
    np.ndarray
        NumPy array containing the satellite image data. Returns empty array if download fails.
    """
    geometry_wgs84 = transform_geometry(geometry, crs)
    ee_geometry = ee.Geometry(geometry_wgs84.__geo_interface__)
    ee_feature = ee.Feature(ee_geometry, {"0": 1})

    try:
        image = satellite.image(ee_feature)
        image_clipped = image.clip(ee_geometry)
        image_np = ee_img_to_numpy(image_clipped, ee_geometry, satellite.pixelSize)
    except Exception:
        logger.exception(
            "Failed to download single image for satellite %s", satellite.shortName, extra={"agl_category": "error"}
        )
        return np.array([])

    logger.info(
        "Downloaded single image for satellite %s (shape=%s)",
        satellite.shortName,
        image_np.shape,
        extra={"agl_category": "success"},
    )
    return image_np


async def _resolve_ee_image_collection(
    ee_expression: ee.ImageCollection,
    invalid_images_threshold: float,
    image_indices: list[int] | None,
) -> tuple[list[str], list[str]]:
    """Fetch image names and indexes from EE, apply threshold and index filters."""
    max_valid_pixels = ee_expression.aggregate_max("ZZ_USER_VALID_PIXELS")
    threshold = ee.Number(max_valid_pixels).multiply(invalid_images_threshold)
    ee_expression = ee_expression.filter(ee.Filter.gte("ZZ_USER_VALID_PIXELS", threshold))

    _gathered = await asyncio.gather(
        asyncio.to_thread(ee_expression.aggregate_array("ZZ_USER_TIME_DUMMY").getInfo),
        asyncio.to_thread(ee_expression.aggregate_array("system:index").getInfo),
    )
    image_names: list[str] = cast(list[str], _gathered[0])
    image_indexes: list[str] = cast(list[str], _gathered[1])

    if image_indices is not None:
        valid_indices = [i for i in image_indices if 0 <= i < len(image_indexes)]
        if not valid_indices:
            return [], []
        image_names = [image_names[i] for i in valid_indices]
        image_indexes = [image_indexes[i] for i in valid_indices]

    return image_names, image_indexes


async def _download_url_to_cache(
    session: aiohttp.ClientSession,
    url: str,
    cache_path: str,
) -> None:
    timeout = aiohttp.ClientTimeout(total=AIOHTTP_TIMEOUT_SECONDS)
    async with session.get(url, timeout=timeout) as response:
        response.raise_for_status()
        content = await response.read()
    # Storage writes (in particular S3 puts) are blocking I/O — run them off
    # the event loop, same as the EE calls elsewhere in this module.
    await asyncio.to_thread(storage.write_bytes, cache_path, content)


async def _fetch_and_download_image(
    chunk_index: int,
    ee_expression: ee.ImageCollection,
    image_names: list[str],
    image_indexes: list[str],
    ee_geometry: ee.Geometry,
    session: aiohttp.ClientSession,
    output_dir: str,
    semaphore: asyncio.Semaphore,
    max_retries_per_chunk: int,
    scale: float | None = None,
    dimensions: int | str | None = None,
) -> tuple[int, bool]:
    """Resolve a single GEE download URL and save its ZIP payload to disk."""
    # Low priority: yields the shared gate to any waiting SITS chunk fetch
    # (see agrigee_lite/ee_priority.py) — imagery is secondary/best-effort.
    # Wait for local admission first; a job's backlog must not reserve global slots.
    async with semaphore, EE_FETCH_GATE.priority(high_priority=False):
        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(max_retries_per_chunk),
                wait=wait_exponential(multiplier=1, min=1, max=30),
            ):
                with attempt:
                    img = ee.Image(
                        ee_expression.filter(ee.Filter.eq("system:index", image_indexes[chunk_index])).first()
                    )
                    params: dict[str, Any] = {"name": image_names[chunk_index], "region": ee_geometry}
                    if scale is not None:
                        params["scale"] = scale
                    elif dimensions is not None:
                        params["dimensions"] = dimensions
                    url = await asyncio.wait_for(
                        asyncio.to_thread(img.getDownloadURL, params),
                        timeout=180,
                    )
                    file_path = storage.child(output_dir, f"{image_names[chunk_index]}.zip")
                    await _download_url_to_cache(session, url, file_path)
            logger.debug(
                "Downloaded image %s (chunk %d).",
                image_names[chunk_index],
                chunk_index,
                extra={"agl_category": "success"},
            )
            return chunk_index, True  # noqa: TRY300
        except RetryError:
            logger.warning(
                "Image chunk %d failed after %d attempts.",
                chunk_index,
                max_retries_per_chunk,
                exc_info=True,
                extra={"agl_category": "error"},
            )
            return chunk_index, False
        except Exception:
            logger.warning(
                "Image chunk %d failed with unexpected error.", chunk_index, exc_info=True, extra={"agl_category": "error"}
            )
            return chunk_index, False



async def _download_single_image_zip_async(
    satellite: SingleImageSatellite,
    ee_feature: ee.Feature,
    ee_geometry: ee.Geometry,
    output_path: str,
    force_redownload: bool,
    max_retries_per_chunk: int,
) -> list[str]:
    """Download a static (time-independent) dataset as a single ZIP.

    Static datasets have no time dimension, so the collection-resolution
    machinery does not apply: resolve one download URL for the satellite's
    single image and save it as ``<shortName>.zip`` in the cache dir.
    """
    image_name = satellite.shortName
    file_path = storage.child(output_path, f"{image_name}.zip")

    if await asyncio.to_thread(storage.exists, file_path):
        if not force_redownload:
            return [image_name]
        await asyncio.to_thread(storage.unlink, file_path)

    await asyncio.to_thread(storage.ensure_dir, output_path)
    img = satellite.image(ee_feature).clip(ee_geometry)

    async with aiohttp.ClientSession() as session:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(max_retries_per_chunk),
            wait=wait_exponential(multiplier=1, min=1, max=30),
        ):
            with attempt:
                url = await asyncio.wait_for(
                    asyncio.to_thread(
                        img.getDownloadURL,
                        # Composited images (e.g. mosaic()) lose their source projection and
                        # default to 1-degree scale on export always pass the native scale.
                        {"name": image_name, "region": ee_geometry, "scale": satellite.pixelSize},
                    ),
                    timeout=180,
                )
                await _download_url_to_cache(session, url, file_path)

    return [image_name]


async def download_multiple_images_async(
    geometry: Polygon | MultiPolygon,
    start_date: pd.Timestamp | str,
    end_date: pd.Timestamp | str,
    satellite: AbstractSatellite,
    invalid_images_threshold: float = 0.5,
    max_parallel_downloads: int = ASYNC_MAX_PARALLEL_DOWNLOADS,
    force_redownload: bool = False,
    image_indices: list[int] | None = None,
    max_retries_per_chunk: int = ASYNC_MAX_RETRIES_PER_CHUNK,
    crs: str | None = None,
    scale: float | None = None,
    dimensions: int | str | None = None,
) -> list[str]:
    """Async version of :func:`download_multiple_images`.

    Identical semantics to the synchronous version but non-blocking: GEE URL
    resolution runs in a thread pool via ``asyncio.to_thread`` and payload
    downloads run through ``aiohttp``, so the event loop stays responsive. Use
    this variant inside the REST API or any other async context.

    Parameters
    ----------
    geometry : Polygon or MultiPolygon
        Area of interest.
    start_date : pd.Timestamp or str
        Start of the date range.
    end_date : pd.Timestamp or str
        End of the date range.
    satellite : AbstractSatellite
        Satellite configuration.
    invalid_images_threshold : float, default 0.5
        Quality filter â see :func:`download_multiple_images`.
    max_parallel_downloads : int, default 40
        Maximum simultaneous downloads.
    force_redownload : bool, default False
        Re-download even if cached ZIPs exist.
    image_indices : list of int or None, optional
        Restrict to specific collection positions.
    max_retries_per_chunk : int, default 5
        Maximum retry attempts per image download.
    scale : float or None, optional
        Resolution in meters/pixel passed to ``getDownloadURL``.  When set,
        Earth Engine resamples the output to this scale before download.
        Mutually exclusive with ``dimensions``; if both are provided,
        ``scale`` takes precedence.  Defaults to ``None`` (native scale).
    dimensions : int or str or None, optional
        Target output size passed to ``getDownloadURL``, e.g. ``512`` or
        ``"512x512"``.  Ignored when ``scale`` is also provided.  Defaults
        to ``None`` (native scale).

    Returns
    -------
    list of str
        Dates of the downloaded images in ``YYYY-MM-DD`` format.
    """
    start_date = _as_date_str(start_date)
    end_date = _as_date_str(end_date)

    geometry_wgs84 = transform_geometry(geometry, crs)
    ee_geometry = ee.Geometry(geometry_wgs84.__geo_interface__)
    ee_feature = ee.Feature(ee_geometry, {"s": start_date, "e": end_date, "0": 1})
    if isinstance(satellite, SingleImageSatellite):
        output_path = _compute_images_cache_dir(
            satellite=satellite,
            start_date=start_date,
            end_date=end_date,
            centroid_x=geometry_wgs84.centroid.x,
            centroid_y=geometry_wgs84.centroid.y,
            invalid_images_threshold=invalid_images_threshold,
            image_indices=image_indices,
            max_retries_per_chunk=max_retries_per_chunk,
            crs=crs,
            scale=scale,
            dimensions=dimensions,
        )
        return await _download_single_image_zip_async(
            satellite=satellite,
            ee_feature=ee_feature,
            ee_geometry=ee_geometry,
            output_path=output_path,
            force_redownload=force_redownload,
            max_retries_per_chunk=max_retries_per_chunk,
        )

    ee_expression = satellite.imageCollection(ee_feature)

    output_path = _compute_images_cache_dir(
        satellite=satellite,
        start_date=start_date,
        end_date=end_date,
        centroid_x=geometry_wgs84.centroid.x,
        centroid_y=geometry_wgs84.centroid.y,
        invalid_images_threshold=invalid_images_threshold,
        image_indices=image_indices,
        max_retries_per_chunk=max_retries_per_chunk,
        crs=crs,
        scale=scale,
        dimensions=dimensions,
    )

    collection_size = await asyncio.to_thread(ee_expression.size().getInfo)
    if collection_size == 0:
        print("No images found for the specified parameters.")
        return []
    print(f"Found {collection_size} images for the specified parameters.")

    image_names, image_indexes = await _resolve_ee_image_collection(
        ee_expression, invalid_images_threshold, image_indices
    )
    if not image_names:
        print("No valid image indices provided.")
        return []
    await asyncio.to_thread(storage.ensure_dir, output_path)

    if force_redownload:
        for f in await asyncio.to_thread(storage.list_files, output_path, ".zip"):
            await asyncio.to_thread(storage.unlink, f)

    existing_zips = await asyncio.to_thread(storage.list_files, output_path, ".zip")
    already_downloaded_stems = {storage.stem(f) for f in existing_zips}
    pending_chunks = sorted(i for i in range(len(image_indexes)) if image_names[i] not in already_downloaded_stems)

    pbar = tqdm(total=len(pending_chunks), desc=f"Downloading images ({storage.name(output_path)})", unit="feature")
    if not pending_chunks:
        pbar.close()
        return image_names

    failed_chunks: list[int] = []
    semaphore = asyncio.Semaphore(max_parallel_downloads)
    connector = aiohttp.TCPConnector(limit=max(max_parallel_downloads, AIOHTTP_CONNECTOR_LIMIT))
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [
            asyncio.create_task(
                _fetch_and_download_image(
                    chunk_index=i,
                    ee_expression=ee_expression,
                    image_names=image_names,
                    image_indexes=image_indexes,
                    ee_geometry=ee_geometry,
                    session=session,
                    output_dir=output_path,
                    semaphore=semaphore,
                    max_retries_per_chunk=max_retries_per_chunk,
                    scale=scale,
                    dimensions=dimensions,
                )
            )
            for i in pending_chunks
        ]

        for task in asyncio.as_completed(tasks):
            chunk_id, success = await task
            if not success:
                failed_chunks.append(chunk_id)
            pbar.update(1)

    pbar.close()

    if failed_chunks:
        raise RuntimeError(f"Failed to download {len(failed_chunks)} image(s): {sorted(failed_chunks)}")

    return image_names
