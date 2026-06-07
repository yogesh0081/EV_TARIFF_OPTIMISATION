# Phase 1: Data Understanding Report

Generated: 2026-06-07T12:59:23.789142

## Data Dictionary

### stations.csv
**Physical EV charging station locations in Shenzhen**
- Granularity: station-level
  - `station_id`: Unique station identifier (1-1706)
  - `latitude`: WGS84 latitude (Shenzhen ~22.5°N)
  - `longitude`: WGS84 longitude (Shenzhen ~114°E)
  - `fast`: Number of DC fast chargers at station
  - `slow`: Number of AC slow chargers at station
  - `count`: Total charger count (fast + slow)

### information.csv
**Grid-level charging zone metadata (UrbanEV aggregation unit)**
- Granularity: grid-level
  - `num`: Row index
  - `grid`: Grid zone ID — joins to occupancy/volume/duration/price columns
  - `count`: Total chargers in grid zone
  - `fast_count`: Fast chargers in grid
  - `slow_count`: Slow chargers in grid
  - `area`: Grid area in km²
  - `lon`: Grid centroid longitude
  - `la`: Grid centroid latitude
  - `CBD`: Central Business District flag (1=CBD, 0=non-CBD)
  - `dynamic_pricing`: Whether grid already has dynamic pricing (1=yes)

### time.csv
**Timestamp index for all time-series files (5-minute intervals)**
- Granularity: temporal index
  - `month`: Month (6-9, Jun-Sep 2022)
  - `day`: Day of month
  - `year`: Year (2022)
  - `hour`: Hour (0-23)
  - `minute`: Minute (0,5,10,...,55)
  - `second`: Second (always 0)

### occupancy.csv
**Number of occupied chargers per grid at each 5-min interval**
- Granularity: grid × timestamp
  - `timestamp`: Integer index (1-8640), maps to time.csv
  - `grid_*`: Count of currently occupied chargers in grid zone

### volume.csv
**Energy delivered (kWh) per grid per 5-min interval**
- Granularity: grid × timestamp
  - `timestamp`: Integer index
  - `grid_*`: Energy volume in kWh for the interval

### duration.csv
**Total charging duration (hours) per grid per 5-min interval**
- Granularity: grid × timestamp
  - `timestamp`: Integer index
  - `grid_*`: Aggregate charging duration in hours

### price.csv
**Electricity tariff per grid per 5-min interval**
- Granularity: grid × timestamp
  - `timestamp`: Integer index
  - `grid_*`: Price in CNY/kWh (range ~0.25-1.34)

### adj.csv
**Spatial adjacency matrix between grid zones (graph edges)**
- Granularity: grid × grid
  - `node_id`: Source grid ID
  - `grid_*`: Binary adjacency (1=neighbors, 0=not)

### distance.csv
**Pairwise geographic distance between grid centroids**
- Granularity: grid × grid
  - `Unnamed: 0`: Row index
  - `grid_*`: Distance in km between grid centroids

### acndata_sessions.json.xlsx
**ACN (Adaptive Charging Network) session-level charging records**
- Granularity: session-level
  - `sessionID`: Unique session identifier
  - `connectionTime`: Vehicle plug-in timestamp
  - `disconnectTime`: Vehicle unplug timestamp
  - `doneChargingTime`: Charging completion timestamp
  - `kWhDelivered`: Energy delivered during session
  - `stationID`: Charger station identifier
  - `siteID`: Site identifier
  - `clusterID`: Charger cluster ID
  - `kWhRequested`: Requested energy (if provided)
  - `minutesAvailable`: Available charging window

## Schema Summary

| Dataset | Rows | Cols | Missing Cols | Duplicates |
|---------|------|------|--------------|------------|
| adj | 247 | 248 | 0 | 0 |
| distance | 247 | 248 | 0 | 0 |
| duration | 8,640 | 248 | 0 | 0 |
| information | 247 | 10 | 0 | 0 |
| occupancy | 8,640 | 248 | 0 | 0 |
| price | 8,640 | 248 | 0 | 0 |
| stations | 1,706 | 6 | 0 | 0 |
| time | 8,640 | 6 | 0 | 0 |
| volume | 8,640 | 248 | 0 | 0 |
| acn_sessions | 16,304 | 27 | 27 | 22 |

## Relationship Map

### Temporal Alignment
- **time.csv_rows**: 8640
- **timeseries_rows**: 8640
- **aligned**: True
- **interval**: 5 minutes
- **period**: 2022-06-19 to 2022-09-18 (approx 92 days)
- **join_key**: time.csv row index (0-based) + 1 = timestamp column

### Spatial Units
- **stations.csv**: 1706 individual stations (station_id)
- **information.csv**: 247 grid zones (grid)
- **timeseries_grids**: 247
- **grids_in_info**: 247
- **grids_in_timeseries_not_info**: 0
- **note**: Time-series use grid IDs; stations.csv uses separate station_id

### Fact Tables
- **occupancy**: Occupied charger count → utilization = occupancy / count
- **volume**: Energy kWh → demand proxy
- **duration**: Charging hours → load intensity
- **price**: Tariff CNY/kWh → revenue = volume × price

### Graph Structure
- **adj.csv**: Binary adjacency for spatial features & congestion spillover
- **distance.csv**: Continuous distance for spatial clustering

### Acn Complement
- **role**: Session-level granularity for waiting time & user behavior
- **join**: Independent dataset; enriches duration/occupancy patterns
