# 🗺️ GIS Data Analysis Project
## Spatial Analysis of Public Facilities & Population Distribution — MetroCity

A **complete, portfolio-quality GIS project** built entirely in Python. All datasets are
generated synthetically — no external downloads required. The project demonstrates an
end-to-end geospatial data science workflow suitable for academic coursework, GitHub
portfolios, and industry interviews.

---

## 📁 Project Structure

```
gis_project/
├── notebooks/
│   └── GIS_Analysis_MetroCity.ipynb   ← Main Jupyter notebook
├── data/
│   ├── vector/                        ← GeoJSON outputs
│   ├── raster/                        ← GeoTIFF layers
│   └── exports/                       ← CSV tables
├── figures/                           ← All PNG/PDF maps
├── reports/
│   └── GIS_Analysis_Report.pdf        ← Full analytical PDF report
├── gis_analysis.py                    ← Standalone script (run without Jupyter)
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Option A — run the standalone script
python gis_analysis.py

# 3. Option B — open the notebook
jupyter notebook notebooks/GIS_Analysis_MetroCity.ipynb
```

---

## 📊 What's Inside

| Section | Methods |
|---|---|
| Dataset Generation | Synthetic polygons, points, rasters in EPSG:32754 |
| Data Exploration | CRS inspection, geometry validation, spatial join |
| Static Maps | Choropleth, facility map, raster layer visualisation |
| Buffer Analysis | 1.5 km hospital catchment, population served |
| Hotspot Analysis | Kernel Density Estimation (KDE) |
| Network Analysis | NetworkX graph, k-d tree nearest neighbour, shortest path |
| Machine Learning | KMeans, DBSCAN clustering; RandomForest density prediction |
| Terrain Analysis | Slope, aspect, composite risk index |
| Spatial Statistics | Moran's I (spatial autocorrelation) |
| Big Data Demo | 100,000 GPS records, spatial indexing benchmark |
| Interactive Dashboard | Folium + HeatMap + MarkerCluster → `gis_dashboard.html` |
| PDF Report | ReportLab multi-page report with all figures & conclusions |

---

## 🗺️ Figures Generated

| Filename | Description |
|---|---|
| `city_boundary.png` | Administrative boundary map |
| `population_density_map.png` | Choropleth: population & density |
| `facility_locations.png` | All facility types on city map |
| `road_network.png` | Road network by classification |
| `hospital_buffers.png` | 1.5 km service area buffers |
| `service_coverage_map.png` | Covered vs uncovered city area |
| `hotspot_analysis.png` | KDE heatmap + density bar chart |
| `shortest_path_map.png` | Network graph + shortest route |
| `cluster_analysis.png` | KMeans & DBSCAN clustering |
| `ml_prediction.png` | Feature importance + RF scatter |
| `risk_assessment_map.png` | Slope, aspect, composite risk |
| `spatial_autocorrelation.png` | Moran's I scatter + KDE |
| `raster_layers.png` | Elevation, temperature, land cover |
| `gis_dashboard.html` | Interactive Folium web map |

---

## 🧑‍💻 Technologies

`geopandas` · `shapely` · `rasterio` · `rioxarray` · `folium` · `networkx` · `scikit-learn` · `scipy` · `matplotlib` · `seaborn` · `reportlab` · `numpy` · `pandas`

---

## 📄 License
MIT — free to use, modify, and share.
