import datetime
import json
import os

import ee
from flask import Flask, jsonify, request
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # السماح لملف index.html بالاتصال بالخادم


def init_ee():
    """تهيئة Google Earth Engine باستخدام متغير البيئة ZD_SARH"""
    creds_json = os.environ.get("ZD_SARH")
    if creds_json:
        info = json.loads(creds_json)
        credentials = ee.ServiceAccountCredentials(
            info["client_email"], key_data=creds_json
        )
        ee.Initialize(credentials)
    else:
        # للتشغيل المحلي على جهازك فقط في حال كنت مسجلاً دخول مسبقاً
        ee.Initialize()


init_ee()


def get_layer_image_and_vis(layer_name: str, date_str: str, region: ee.Geometry):
    """بناء الصورة وإعدادات العرض لكل طبقة مطلوبة في index.html"""
    target_date = ee.Date(date_str)
    start_date = target_date.advance(-15, "day")
    end_date = target_date.advance(1, "day")

    # 1) طبقة حرارية NO2 (Sentinel-5P)
    if layer_name == "N2_Heat":
        col = (
            ee.ImageCollection("COPERNICUS/S5P/NRTI/L3_NO2")
            .filterBounds(region)
            .filterDate(start_date, end_date)
            .select("tropospheric_NO2_column_number_density")
        )
        if col.size().getInfo() == 0:
            return None, None, "لا توجد بيانات NO2 متاحة في هذه الفترة."
        img = col.median().clip(region)
        vis = {
            "min": 0.0,
            "max": 0.0002,
            "palette": ["black", "blue", "purple", "cyan", "green", "yellow", "red"],
        }
        return img, vis, None

    # 2) باقي الطبقات تعتمد على Sentinel-2
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 35))
        .median()
        .clip(region)
    )

    ndvi = s2.normalizedDifference(["B8", "B4"]).rename("NDVI")
    ndwi = s2.normalizedDifference(["B3", "B8"]).rename("NDWI")
    # مؤشر ملوحة التربة
    salinity = s2.select("B4").multiply(s2.select("B3")).sqrt().divide(1000).rename("Salinity")
    # مؤشر بسيط للتغيرات/البقع الزيتية
    oil_index = s2.normalizedDifference(["B11", "B4"]).rename("OIL")

    if layer_name == "Vegetation":
        return ndvi, {"min": -0.2, "max": 0.8, "palette": ["brown", "yellow", "green"]}, None

    if layer_name == "WaterH2O":
        return ndwi, {"min": -0.5, "max": 0.5, "palette": ["white", "cyan", "blue"]}, None

    if layer_name == "Salinity":
        return salinity, {"min": 0.2, "max": 2.5, "palette": ["green", "yellow", "orange", "white"]}, None

    if layer_name == "OilSpill":
        return oil_index, {"min": -0.4, "max": 0.4, "palette": ["black", "purple", "red", "yellow"]}, None

    if layer_name == "oilsara":
        # شعلات حرق الغاز (اعتماداً على النطاقين SWIR B12 و B11)
        flare = s2.select("B12").divide(s2.select("B11").add(1)).rename("FLARE")
        return flare, {"min": 0.5, "max": 2.0, "palette": ["black", "orange", "yellow", "red"]}, None

    if layer_name == "Desertication":
        bare = s2.normalizedDifference(["B11", "B8"]).rename("BARE")
        return bare, {"min": -0.5, "max": 0.5, "palette": ["green", "khaki", "saddlebrown"]}, None

    # الافتراضي: Pollution (التغيرات البيئية)
    pollution = s2.normalizedDifference(["B11", "B3"]).rename("POLLUTION")
    return pollution, {"min": -0.5, "max": 0.5, "palette": ["blue", "yellow", "orange", "red"]}, None


@app.route("/api/layer", methods=["POST"])
def api_layer():
    try:
        data = request.get_json(force=True)
        layer = data.get("layer", "Pollution")
        date1 = data.get("date1", datetime.date.today().isoformat())
        lon = float(data.get("lon", 46.30644))
        lat = float(data.get("lat", 30.94343))
        radius = float(data.get("radius", 4000))

        region = ee.Geometry.Point([lon, lat]).buffer(radius)
        img, vis, err = get_layer_image_and_vis(layer, date1, region)
        if err:
            return jsonify({"error": err}), 400

        map_id = img.getMapId(vis)
        tile_url = map_id["tile_fetcher"].url_format

        return jsonify({
            "tile_url": tile_url,
            "rain_warning": False,
            "rain_message": ""
        })
    except Exception as e:
        return jsonify({"error": f"خطأ أثناء معالجة الطبقة: {str(e)}"}), 500


@app.route("/api/area", methods=["POST"])
def api_area():
    try:
        data = request.get_json(force=True)
        layer = data.get("layer", "Pollution")
        date1 = data.get("date1", datetime.date.today().isoformat())
        lon = float(data.get("lon", 46.30644))
        lat = float(data.get("lat", 30.94343))
        radius = float(data.get("radius", 4000))

        region = ee.Geometry.Point([lon, lat]).buffer(radius)
        img, vis, err = get_layer_image_and_vis(layer, date1, region)
        if err:
            return jsonify({"error": err}), 400

        # حساب المساحة للأجزاء التي تتجاوز العتبة المتوسطة للمؤشر
        threshold = (vis["min"] + vis["max"]) / 2.0
        mask = img.gt(threshold)
        area_img = mask.multiply(ee.Image.pixelArea())

        scale = 1000 if layer == "N2_Heat" else 30
        stats = area_img.reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=region,
            scale=scale,
            maxPixels=1e9,
        ).getInfo()

        area_m2 = float(list(stats.values())[0] or 0.0) if stats else 0.0
        area_km2 = round(area_m2 / 1e6, 3)

        return jsonify({
            "area_m2": round(area_m2, 1),
            "area_km2": area_km2
        })
    except Exception as e:
        return jsonify({"error": f"خطأ أثناء حساب المساحة: {str(e)}"}), 500


@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "ok", "message": "GEE Backend is running"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
