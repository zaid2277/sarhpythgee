import json
import os
from flask import Flask, jsonify, request
from flask_cors import CORS
import ee

app = Flask(__name__)
CORS(app)

# =========================================================================
# تهيئة Google Earth Engine
# =========================================================================
def init_ee():
    key_path = os.environ.get("EE_SERVICE_ACCOUNT_KEY", "/home/zaid919191/service_account.json")
    if os.path.exists(key_path):
        with open(key_path, "r", encoding="utf-8") as f:
            key_data = json.load(f)
        client_email = key_data.get("client_email")
        credentials = ee.ServiceAccountCredentials(client_email, key_path)
        ee.Initialize(credentials)
    else:
        ee.Initialize()

try:
    init_ee()
    EE_READY = True
    EE_ERROR = None
except Exception as e:
    EE_READY = False
    EE_ERROR = str(e)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "GEE Backend is running",
        "status": "ok" if EE_READY else "error",
        "ee_error": EE_ERROR
    })


# =========================================================================
# معالجة صور الأقمار الصناعية ومعادلات المؤشرات (مطابقة لكود GEE)
# =========================================================================
def get_processed_image_for_date(roi, target_date, include_gas=False):
    start15 = target_date.advance(-15, "day")
    end15 = target_date.advance(15, "day")
    start25 = target_date.advance(-25, "day")
    end25 = target_date.advance(25, "day")

    base_col = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(roi)

    col_tier1 = base_col.filterDate(start15, end15).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 15))
    col_tier2 = base_col.filterDate(start15, end15).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
    col_tier3 = base_col.filterDate(start25, end25).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 35))

    selected_col = ee.ImageCollection(
        ee.Algorithms.If(
            col_tier1.size().gt(0),
            col_tier1,
            ee.Algorithms.If(col_tier2.size().gt(0), col_tier2, col_tier3)
        )
    )

    image = selected_col.median()

    ndvi = image.normalizedDifference(["B8", "B4"])
    ndvi_mask = ndvi.gt(0.3)

    Z = image.select("B5").eq(0).Or(image.select("B3").eq(0)).Or(image.select("B4").eq(0))

    ti = image.expression("(B11 - B12) / (B4 + B11)", {
        "B4": image.select("B4"),
        "B11": image.select("B11"),
        "B12": image.select("B12")
    }).rename("SWIR_Ratio2")

    ndwi2 = image.normalizedDifference(["B3", "B8"]).rename("NDWI2")
    ndvi2 = image.normalizedDifference(["B8", "B4"]).rename("NDVI2")

    vis_bands = {
        "B2": image.select("B2").divide(10000),
        "B3": image.select("B3").divide(10000),
        "B4": image.select("B4").divide(10000)
    }
    dark_oil_index = image.expression("sqrt((1 - B2) * (1 - B3) * (1 - B4))", vis_bands)
    liquid_oil_mask = dark_oil_index.gt(0.93)

    oil_index = image.normalizedDifference(["B11", "B4"])
    oil_index3 = image.expression("(B11 + B12) / (B8 + 1)", {
        "B11": image.select("B11"),
        "B12": image.select("B12"),
        "B8": image.select("B8")
    }).rename("Oil3")
    gaslares = image.select("B12").divide(image.select("B11")).rename("lares")

    soil_oil_mask = (
        oil_index.gt(0.2)
        .And(oil_index.lt(0.45))
        .And(image.select("B4").lt(750))
        .And(image.select("B11").lt(2000))
    )

    # 1) الانسكابات الزيتية البترولية
    zd1 = (
        oil_index.gt(0.1)
        .And(ndvi2.gte(-0.2)).And(ndvi2.lte(0.1))
        .And(image.select("B4").lt(750))
        .And(image.select("B5").lt(1200))
        .And(oil_index3.gt(3)).And(oil_index3.lt(20)).And(gaslares.gt(0.88))
        .And(ti.gt(0.002)).And(ti.lt(0.1)).And(image.select("B12").gt(0))
        .And(ndwi2.lte(0))
    )
    oil_spill_mask = (
        oil_index.gt(0.1)
        .And(ndvi2.gte(-0.2)).And(ndvi2.lte(0.1))
        .And(image.select("B4").lt(750))
        .And(image.select("B5").lt(1200))
        .And(image.select("B4").gt(image.select("B3")))
        .And(image.select("B12").gt(0))
        .And(oil_index3.gt(3)).And(oil_index3.lt(20)).And(gaslares.gt(0.88))
        .And(ti.gt(0.002)).And(ti.lt(0.1)).And(ndwi2.lte(0))
        .Or(Z).And(zd1)
    )
    clean_oil_spill = oil_spill_mask.updateMask(oil_spill_mask)

    # التغيرات البيئية
    combined_oil_mask = liquid_oil_mask.Or(soil_oil_mask)
    clean_oil = combined_oil_mask.updateMask(combined_oil_mask)

    # 2) تلوث الأنهر
    zd2 = (
        oil_index.gt(0)
        .And(ndvi2.lte(1))
        .And(image.select("B3").lt(911))
        .And(image.select("B5").lt(1200))
        .And(oil_index3.gt(0)).And(oil_index3.lt(999)).And(gaslares.lt(1))
        .And(ti.gt(0)).And(ti.lt(0.3)).And(image.select("B12").gt(0))
        .And(ndwi2.lte(1))
    )
    river_pollution_mask = (
        oil_index.gt(0)
        .And(ndvi2.lte(1))
        .And(image.select("B3").lt(911))
        .And(image.select("B5").lt(1200))
        .And(image.select("B4").lt(image.select("B3")))
        .And(image.select("B3").gt(0))
        .And(image.select("B12").gt(0))
        .And(oil_index3.gt(1)).And(oil_index3.lt(999)).And(gaslares.lt(1))
        .And(ti.gt(0)).And(ti.lt(0.3)).And(ndwi2.lte(1))
        .Or(Z).And(zd2)
    )
    clean_river_pollution = river_pollution_mask.updateMask(river_pollution_mask)

    # 3) قشط التربة
    zd_scrap = (
        oil_index.gt(0)
        .And(ndvi2.lte(1))
        .And(image.select("B3").gt(2000))
        .And(image.select("B5").gt(1200))
        .And(oil_index3.gt(0)).And(oil_index3.lt(999)).And(gaslares.lt(1))
        .And(ti.gt(0)).And(ti.lt(0.3)).And(image.select("B12").gt(0))
        .And(ndwi2.lte(1)).And(dark_oil_index.gte(0.67)).And(dark_oil_index.lte(0.7))
    )
    soil_scraping_mask = (
        oil_index.gt(0)
        .And(ndvi2.lte(1))
        .And(image.select("B3").gt(2000))
        .And(image.select("B5").gt(1200))
        .And(image.select("B4").gt(image.select("B3")))
        .And(image.select("B3").gt(0))
        .And(image.select("B12").gt(0))
        .And(oil_index3.gt(1)).And(oil_index3.lt(999)).And(gaslares.lt(1))
        .And(ti.gt(0)).And(ti.lt(0.3)).And(ndwi2.lte(1))
        .And(dark_oil_index.gte(0.67)).And(dark_oil_index.lte(0.7))
        .Or(Z).And(zd_scrap)
    )
    clean_soil_scraping = soil_scraping_mask.updateMask(soil_scraping_mask)

    # شعلات حرق الغاز
    gaslares1 = image.select("B12").divide(image.select("B11")).rename("lares")
    zdsara = gaslares1.gt(1.6)
    oilsara = zdsara.updateMask(zdsara)

    # المياه
    ndwi = image.normalizedDifference(["B3", "B8"]).rename("NDWI")
    water_mask = ndwi.gt(0.1)
    clean_water = water_mask.updateMask(water_mask)
    mndwi = image.normalizedDifference(["B3", "B11"])
    enhanced_ndwi = ndwi.max(mndwi).rename("NDWI_Enhanced")

    # التصحر والقشط
    ndsi = image.normalizedDifference(["B11", "B8"]).rename("NDSI")
    desert_mask = ndsi.gt(0.2).And(ndvi.lt(0.15)).And(ndwi.lt(0.0)).Or(soil_scraping_mask)
    clean_desert = desert_mask.updateMask(desert_mask)

    # تسبخ التربة
    salinity_index = image.normalizedDifference(["B4", "B2"]).rename("SalinityIndex")
    salinity_mask = (
        salinity_index.gt(0.18)
        .And(image.select("B4").gt(1500))
        .And(image.select("B3").gt(1400))
        .And(ndvi.lt(0.2))
        .And(ndwi.lt(0.0))
    )
    clean_salinity = salinity_mask.updateMask(salinity_mask)

    all_combined = (
        combined_oil_mask
        .Or(zdsara)
        .Or(ndvi_mask)
        .Or(river_pollution_mask)
        .Or(water_mask)
        .Or(desert_mask)
        .Or(salinity_mask)
    )
    clean_all = all_combined.updateMask(all_combined)

    base_out = (
        image
        .addBands(clean_oil.rename("Pollution"))
        .addBands(clean_oil_spill.rename("OilSpill"))
        .addBands(clean_river_pollution.rename("RiverPollution"))
        .addBands(clean_soil_scraping.rename("SoilScraping"))
        .addBands(oilsara.rename("oilsara"))
        .addBands(ndvi_mask.rename("Vegetation"))
        .addBands(clean_water.rename("WaterH2O"))
        .addBands(enhanced_ndwi)
        .addBands(clean_desert.rename("Desertication"))
        .addBands(clean_salinity.rename("Salinity"))
        .addBands(clean_all.rename("AllIndicators"))
    )

    if not include_gas:
        return base_out.clip(roi)

    s5p_start = target_date.advance(-10, "day")
    s5p_end = target_date.advance(10, "day")

    ean_n2 = ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_NO2").filterBounds(roi).filterDate(s5p_start, s5p_end).select("tropospheric_NO2_column_number_density").mean()
    n2_mask = ean_n2.gt(0.0001)
    clean_n2 = n2_mask.updateMask(n2_mask)

    ean_s2 = ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_SO2").filterBounds(roi).filterDate(s5p_start, s5p_end).select("SO2_column_number_density").mean()
    s2_mask = ean_s2.gt(0.0005)
    clean_s2 = s2_mask.updateMask(s2_mask)

    ean_ch4 = ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_CH4").filterBounds(roi).filterDate(s5p_start, s5p_end).select("CH4_column_volume_mixing_ratio_dry_air").mean()
    ch4_mask = ean_ch4.gt(1900)
    clean_ch4 = ch4_mask.updateMask(ch4_mask)

    ean_c = ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_CO").filterBounds(roi).filterDate(s5p_start, s5p_end).select("CO_column_number_density").mean()
    c_mask = ean_c.gt(0.035)
    clean_c = c_mask.updateMask(c_mask)

    gas_mask = n2_mask.Or(s2_mask).Or(ch4_mask).Or(c_mask)
    clean_gas = gas_mask.updateMask(gas_mask)

    return (
        base_out
        .addBands(clean_gas.rename("GasEissis"))
        .addBands(clean_n2.rename("N2_Pixels")).addBands(ean_n2.rename("N2_Heat"))
        .addBands(clean_s2.rename("S2_Pixels")).addBands(ean_s2.rename("S2_Heat"))
        .addBands(clean_ch4.rename("CH4_Pixels")).addBands(ean_ch4.rename("CH4_Heat"))
        .addBands(clean_c.rename("C_Pixels")).addBands(ean_c.rename("C_Heat"))
        .clip(roi)
    )


VIS_CONFIG = {
    "Pollution":     {"palette": ["red"]},
    "OilSpill":      {"palette": ["#b5179e"]},
    "RiverPollution":{"palette": ["red"]},
    "SoilScraping":  {"palette": ["brown"]},
    "oilsara":       {"palette": ["orange"]},
    "Vegetation":    {"palette": ["green"]},
    "WaterH2O":      {"palette": ["blue"]},
    "NDWI_Enhanced": {"min": 0.05, "max": 0.65, "palette": ["lightgreen", "mediumaquamarine", "lightseagreen", "teal", "darkcyan"]},
    "Desertication": {"palette": ["brown"]},
    "Salinity":      {"palette": ["magenta"]},
    "AllIndicators": {"palette": ["red"]},
    "N2_Heat":       {"min": 0, "max": 0.00025, "palette": ["navy", "blue", "cyan", "yellow", "orange", "red"]},
    "S2_Heat":       {"min": 0, "max": 0.0015, "palette": ["navy", "blue", "cyan", "yellow", "orange", "red"]},
    "CH4_Heat":      {"min": 1850, "max": 1980, "palette": ["navy", "blue", "cyan", "yellow", "orange", "red"]},
    "C_Heat":        {"min": 0.02, "max": 0.05, "palette": ["navy", "blue", "cyan", "yellow", "orange", "red"]},
}


def check_rain_warning(roi, date_str):
    try:
        dt = ee.Date(date_str)
        sample = roi.centroid(100)
        era = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").filterBounds(sample).filterDate(dt.advance(-7, "day"), dt.advance(1, "day"))
        val = ee.Algorithms.If(
            era.size().gt(0),
            era.select("total_precipitation_sum").sum().multiply(1000).reduceRegion(
                reducer=ee.Reducer.mean(), geometry=sample, scale=11132, bestEffort=True
            ).get("total_precipitation_sum"),
            0
        ).getInfo()
        if val is not None and float(val) > 0.1:
            return True, "⚠️ تنبيه: بسبب سوء الأحوال الجوية للرقعة قد تتأثر بعض البكسلات."
    except Exception:
        pass
    return False, ""


@app.route("/api/layer", methods=["POST"])
def api_layer():
    if not EE_READY:
        return jsonify({"error": f"EE not initialized: {EE_ERROR}"}), 500

    body = request.get_json(silent=True) or {}
    layer = body.get("layer", "Pollution")
    date1_str = body.get("date1") or "2026-07-06"
    lon = float(body.get("lon", 46.30644))
    lat = float(body.get("lat", 30.94343))
    radius = float(body.get("radius", 4000))

    try:
        roi = ee.Geometry.Point([lon, lat]).buffer(radius)
        target_date = ee.Date(date1_str)
        include_gas = layer in ("N2_Heat", "S2_Heat", "CH4_Heat", "C_Heat", "GasEissis")

        img = get_processed_image_for_date(roi, target_date, include_gas=include_gas)
        band = img.select(layer)
        if layer not in ("N2_Heat", "S2_Heat", "CH4_Heat", "C_Heat", "NDWI_Enhanced"):
            band = band.updateMask(band)

        vis = VIS_CONFIG.get(layer, {"palette": ["red"]})
        map_id = band.getMapId(vis)
        tile_url = map_id["tile_fetcher"].url_format

        rain_warn, rain_msg = check_rain_warning(roi, date1_str)

        return jsonify({
            "tile_url": tile_url,
            "layer": layer,
            "rain_warning": rain_warn,
            "rain_message": rain_msg
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/area", methods=["POST"])
def api_area():
    if not EE_READY:
        return jsonify({"error": f"EE not initialized: {EE_ERROR}"}), 500

    body = request.get_json(silent=True) or {}
    layer = body.get("layer", "Pollution")
    date1_str = body.get("date1") or "2026-07-06"
    lon = float(body.get("lon", 46.30644))
    lat = float(body.get("lat", 30.94343))
    radius = float(body.get("radius", 4000))

    try:
        roi = ee.Geometry.Point([lon, lat]).buffer(radius)
        target_date = ee.Date(date1_str)
        include_gas = layer in ("N2_Heat", "S2_Heat", "CH4_Heat", "C_Heat", "GasEissis")

        img = get_processed_image_for_date(roi, target_date, include_gas=include_gas)
        band_name = "N2_Pixels" if layer == "N2_Heat" else (
            "S2_Pixels" if layer == "S2_Heat" else (
                "CH4_Pixels" if layer == "CH4_Heat" else (
                    "C_Pixels" if layer == "C_Heat" else layer
                )
            )
        )
        clipped = img.select(band_name).clip(roi)
        area_img = ee.Image.pixelArea().updateMask(clipped)
        scale = 2000 if include_gas else 20

        res = area_img.reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=roi,
            scale=scale,
            tileScale=4,
            maxPixels=1e9,
            bestEffort=True
        ).get("area", 0).getInfo() or 0.0

        return jsonify({
            "area_m2": round(float(res), 2),
            "area_km2": round(float(res) / 1e6, 4)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
