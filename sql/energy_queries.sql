-- 1. Hourly Diurnal Load Profile (2012-2014)
-- name: diurnal_load_profile
SELECT
    EXTRACT('hour' FROM timestamp)::INTEGER AS hour_of_day,
    ROUND(AVG(total_grid_kwh), 2) AS avg_grid_kwh,
    ROUND(MAX(total_grid_kwh), 2) AS max_grid_kwh,
    ROUND(MIN(total_grid_kwh), 2) AS min_grid_kwh
FROM hourly_grid
WHERE timestamp >= '2012-01-01'
GROUP BY hour_of_day
ORDER BY hour_of_day;

-- 2. Weekday vs Weekend Load Comparison (2012-2014)
-- name: weekday_vs_weekend
SELECT
    CASE WHEN EXTRACT('isodow' FROM timestamp) IN (6, 7) THEN 'Weekend' ELSE 'Weekday' END AS day_type,
    COUNT(*) AS hours_count,
    ROUND(AVG(total_grid_kwh), 2) AS avg_hourly_kwh,
    ROUND(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY total_grid_kwh), 2) AS p95_hourly_kwh
FROM hourly_grid
WHERE timestamp >= '2012-01-01'
GROUP BY day_type
ORDER BY avg_hourly_kwh DESC;

-- 3. Monthly Grid Consumption & Active Client Ramp-Up
-- name: monthly_grid_trend
SELECT
    STRFTIME(timestamp, '%Y-%m') AS year_month,
    ROUND(SUM(total_grid_kwh), 2) AS total_monthly_kwh,
    ROUND(AVG(total_grid_kwh), 2) AS avg_hourly_kwh,
    ROUND(AVG(active_clients), 1) AS avg_active_clients
FROM hourly_grid
GROUP BY year_month
ORDER BY year_month;

-- 4. Top 10 Highest-Consumption Clients (2011-2014)
-- name: top_clients_summary
SELECT
    client_id,
    mean_hourly_kwh,
    max_hourly_kwh,
    total_kwh_2011_2014,
    nonzero_pct_2012_2014
FROM client_summary
ORDER BY total_kwh_2011_2014 DESC
LIMIT 10;

-- 5. Top 10 Peak Load Days
-- name: top_peak_days
SELECT
    STRFTIME(date, '%Y-%m-%d') AS peak_date,
    ROUND(daily_total_kwh, 2) AS daily_total_kwh,
    ROUND(daily_peak_kwh, 2) AS daily_peak_kwh,
    ROUND(avg_active_clients, 1) AS avg_active_clients
FROM daily_grid
ORDER BY daily_peak_kwh DESC
LIMIT 10;
