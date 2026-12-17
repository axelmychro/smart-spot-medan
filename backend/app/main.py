"""
REST API Smart-Spot Medan (Modul 4) berbasis FastAPI.

Modul ini adalah jembatan antara engine AI Python di backend
(haversine.py, fuzzy_engine.py, route_optimizer.py) dengan antarmuka
web di frontend. Frontend tidak perlu tahu cara kerja Fuzzy Logic;
ia cukup mengirim request JSON dan menerima response JSON.

Endpoint yang disediakan:
    GET  /                  Health-check status server.
    GET  /api/destinations  Seluruh daftar destinasi dari CSV.
    POST /api/recommend     Rekomendasi berperingkat + rute optimal.

Jalankan dari folder backend/ dengan:
    uvicorn app.main:app --reload
lalu buka dokumentasi interaktif di http://127.0.0.1:8000/docs
"""

import csv
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from app.fuzzy_engine import evaluate_destination
from app.haversine import DEFAULT_ORIGIN, calculate_haversine
from app.route_optimizer import (
    is_open_at,
    optimize_route,
    parse_time_to_minutes,
)

app = FastAPI(
    title="Smart-Spot Medan API",
    description=(
        "API rekomendasi rute dan prioritas kunjungan wisata/kuliner "
        "Kota Medan berbasis Fuzzy Logic (Mamdani), jarak Haversine, "
        "dan optimasi rute Nearest Neighbor."
    ),
    version="1.0.0",
)

# CORS: browser memblokir request dari origin berbeda (mis. frontend
# di http://127.0.0.1:5500 memanggil API di http://127.0.0.1:8000)
# kecuali server mengizinkannya lewat header CORS. Untuk kemudahan
# pengembangan lokal semua origin diizinkan ("*"); pada deployment
# produksi daftar ini harus dipersempit ke domain frontend saja.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------------------------------------------------
# Skema input POST /api/recommend (validasi Pydantic).
# Semua field opsional: frontend boleh mengirim {} dan nilai default
# Lapangan Merdeka Medan yang dipakai. Nilai di luar batas (mis.
# top_n = 99 atau origin_lat = 200) otomatis ditolak FastAPI dengan
# HTTP 422 sebelum masuk ke logika bisnis.
# ----------------------------------------------------------------------
class RecommendRequest(BaseModel):
    origin_lat: float = Field(
        default=DEFAULT_ORIGIN[0],
        ge=-90,
        le=90,
        description="Latitude titik awal pengguna (default Lapangan Merdeka).",
    )
    origin_lon: float = Field(
        default=DEFAULT_ORIGIN[1],
        ge=-180,
        le=180,
        description="Longitude titik awal pengguna (default Lapangan Merdeka).",
    )
    max_budget: float | None = Field(
        default=None,
        ge=0,
        description="Filter bujet maksimal dalam Rupiah; None = tanpa filter.",
    )
    category: str | None = Field(
        default=None,
        description='Filter kategori, mis. "Kuliner"/"Wisata"; '
        'None atau "Semua" = tanpa filter.',
    )
    top_n: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Jumlah destinasi dalam rute kunjungan (1-10).",
    )
    start_time: str | None = Field(
        default=None,
        description='Jam mulai berangkat format "HH:MM", mis. "09:00" '
        'atau "21:30"; None = jam buka tidak disaring.',
    )
    available_minutes: int | None = Field(
        default=None,
        ge=1,
        le=1440,
        description="Total waktu tersedia dalam menit (tempuh + "
        "kunjungan); None = tanpa batas waktu.",
    )

    @field_validator("start_time")
    @classmethod
    def validate_start_time(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if parse_time_to_minutes(value) is None:
            raise ValueError('start_time harus berformat "HH:MM" (00:00-23:59).')
        return value.strip()


# ----------------------------------------------------------------------
# Pemuatan dataset CSV.
# Dataset dibaca dari ../data/destinasi_medan.csv dan di-cache di
# memori; cache diperbarui otomatis jika file CSV berubah (mtime
# berbeda), jadi tim data bisa mengganti dataset tanpa restart server.
# ----------------------------------------------------------------------
CSV_PATH = (Path(__file__).resolve().parent / "../data/destinasi_medan.csv").resolve()

_dataset_cache: dict = {"mtime": None, "destinations": []}


def _parse_row(row: dict) -> dict | None:
    """Mengubah satu baris CSV menjadi dict bertipe benar.

    Mengembalikan None untuk baris yang koordinat/harga/rating-nya
    kosong atau tidak valid, supaya satu baris rusak tidak membuat
    seluruh API gagal.
    """
    try:
        return {
            "place_id": int(float(row["place_id"])),
            "place_name": str(row["place_name"]).strip(),
            "category": str(row["category"]).strip(),
            "latitude": float(row["latitude"]),
            "longitude": float(row["longitude"]),
            "price": float(row["price"]),
            "rating": float(row["rating"]),
            "review_count": int(float(row.get("review_count") or 0)),
            "open_time": str(row.get("open_time") or "").strip() or None,
            "close_time": str(row.get("close_time") or "").strip() or None,
            "visit_duration": (
                int(float(row["visit_duration"]))
                if row.get("visit_duration") not in (None, "")
                else None
            ),
        }
    except (KeyError, TypeError, ValueError):
        return None


def load_destinations() -> list[dict]:
    """Mengembalikan seluruh destinasi dari CSV (dengan cache mtime)."""
    if not CSV_PATH.exists():
        raise HTTPException(
            status_code=500,
            detail=f"File dataset tidak ditemukan: {CSV_PATH}",
        )

    mtime = CSV_PATH.stat().st_mtime
    if _dataset_cache["mtime"] != mtime:
        with CSV_PATH.open(newline="", encoding="utf-8-sig") as csv_file:
            destinations = [
                parsed
                for row in csv.DictReader(csv_file)
                if (parsed := _parse_row(row)) is not None
            ]
        _dataset_cache["mtime"] = mtime
        _dataset_cache["destinations"] = destinations

    # Salinan per item agar pemanggil bebas menambah field hasil
    # perhitungan tanpa mengotori cache.
    return [dict(dest) for dest in _dataset_cache["destinations"]]


# ----------------------------------------------------------------------
# Endpoint
# ----------------------------------------------------------------------
@app.get("/")
def health_check() -> dict:
    """Health-check: memastikan server hidup dan dataset terbaca."""
    destinations = load_destinations()
    return {
        "status": "ok",
        "service": "Smart-Spot Medan API",
        "version": app.version,
        "destinations_loaded": len(destinations),
        "docs": "/docs",
    }


@app.get("/api/destinations")
def list_destinations() -> dict:
    """Mengembalikan seluruh daftar destinasi dari dataset CSV."""
    destinations = load_destinations()
    return {
        "total": len(destinations),
        "destinations": destinations,
    }


@app.post("/api/recommend")
def recommend(request: RecommendRequest) -> dict:
    """
    Endpoint utama rekomendasi.

    Alur: saring kandidat (kategori + bujet per tempat + jam buka
    pada start_time) -> hitung jarak Haversine dari titik awal ->
    nilai skor fuzzy tiap kandidat -> urutkan peringkat -> susun rute
    Nearest Neighbor untuk top_n terbaik dengan simulasi kendala
    available_minutes dan max_budget total. Waktu eksekusi diukur dengan
    time.perf_counter() dan disertakan sebagai execution_time_ms
    (bukti efisiensi komputasi untuk pengujian).
    """
    start = time.perf_counter()
    origin = (request.origin_lat, request.origin_lon)

    # 1. Saring kandidat: kategori, bujet per tempat, dan jam buka
    #    pada start_time (termasuk tutup lewat tengah malam).
    category = (request.category or "").strip()
    filter_category = category.lower() not in ("", "semua")
    start_minutes = parse_time_to_minutes(request.start_time)

    candidates = []
    for dest in load_destinations():
        if filter_category and dest["category"].lower() != category.lower():
            continue
        if request.max_budget is not None and dest["price"] > request.max_budget:
            continue
        if start_minutes is not None and not is_open_at(
            dest.get("open_time"), dest.get("close_time"), start_minutes
        ):
            continue
        candidates.append(dest)

    # 2. Nilai tiap kandidat: jarak Haversine + skor fuzzy.
    recommendations = []
    for dest in candidates:
        distance_km = calculate_haversine(
            origin[0], origin[1], dest["latitude"], dest["longitude"]
        )
        evaluation = evaluate_destination(
            distance_km=distance_km,
            price=dest["price"],
            rating=dest["rating"],
        )
        recommendations.append(
            {
                **dest,
                "distance_from_origin_km": distance_km,
                **evaluation,
            }
        )

    # 3. Peringkat semua kandidat dari skor fuzzy tertinggi; seri
    #    dipecahkan review_count tertinggi (spesifikasi Tora), lalu
    #    jarak terdekat dari titik awal.
    recommendations.sort(
        key=lambda item: (
            -item["fuzzy_score"],
            -int(item.get("review_count") or 0),
            item["distance_from_origin_km"],
        )
    )
    for rank, item in enumerate(recommendations, start=1):
        item["rank"] = rank

    # 4. Rute kunjungan optimal untuk top_n terbaik. optimize_route
    #    sendiri yang mengeluarkan destinasi <= 0,05 km dari titik
    #    awal, jadi titik awal tidak ikut menjadi tujuan rute.
    optimized_route = optimize_route(
        origin,
        recommendations,
        top_n=request.top_n,
        available_minutes=request.available_minutes,
        max_budget=request.max_budget,
        start_time=request.start_time,
    )

    execution_time_ms = round((time.perf_counter() - start) * 1000, 2)

    return {
        "origin": {"latitude": origin[0], "longitude": origin[1]},
        "execution_time_ms": execution_time_ms,
        "total_candidates": len(recommendations),
        "applied_filters": {
            "category": category if filter_category else None,
            "max_budget": request.max_budget,
            "start_time": request.start_time,
            "available_minutes": request.available_minutes,
            "top_n": request.top_n,
        },
        "recommendations": recommendations,
        "optimized_route": optimized_route,
    }
