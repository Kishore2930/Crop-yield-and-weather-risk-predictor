"""Reference Google Earth Engine (Sentinel-2 L2A) extraction template.

Install `earthengine-api` and authenticate (`ee.Authenticate()`) to swap
the simulated satellite series in `src/data_pipeline.py` with live imagery.
"""

from __future__ import annotations


def fetch_sentinel2_indices_gee(
    district_name: str,
    lat: float,
    lon: float,
    start_date: str = "2025-01-01",
    end_date: str = "2025-12-31",
    buffer_meters: int = 10000,
) -> dict:
    """Compute cloud-masked mean NDVI, EVI, and NDWI over a district ROI via GEE."""
    import ee  # type: ignore[import-not-found]

    ee.Initialize()
    roi = ee.Geometry.Point([lon, lat]).buffer(buffer_meters)

    def mask_s2_clouds(img):
        qa = img.select("QA60")
        cloud_bit = 1 << 10
        cirrus_bit = 1 << 11
        mask = qa.bitwiseAnd(cloud_bit).eq(0).And(qa.bitwiseAnd(cirrus_bit).eq(0))
        return img.updateMask(mask).divide(10000)

    def add_indices(img):
        ndvi = img.normalizedDifference(["B8", "B4"]).rename("NDVI")
        ndwi = img.normalizedDifference(["B3", "B8"]).rename("NDWI")
        evi = img.expression(
            "2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))",
            {"NIR": img.select("B8"), "RED": img.select("B4"), "BLUE": img.select("B2")},
        ).rename("EVI")
        return img.addBands([ndvi, ndwi, evi])

    col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
        .map(mask_s2_clouds)
        .map(add_indices)
    )

    stats = col.select(["NDVI", "EVI", "NDWI"]).mean().reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=roi,
        scale=100,
        maxPixels=1e8,
    ).getInfo()
    return {"district": district_name, "start_date": start_date, "end_date": end_date, **stats}
