-- name: Race wins per driver and season
SELECT r.year, d.name_acronym AS driver, COUNT(*) AS wins
FROM results res
JOIN races r   ON r.session_key = res.session_key
JOIN drivers d ON d.session_key = res.session_key AND d.driver_number = res.driver_number
WHERE res.position = 1
GROUP BY r.year, d.name_acronym
ORDER BY r.year, wins DESC, driver;

-- name: Constructors' points per season (race points only: sprint points are not in the data, so totals are below official standings)
SELECT r.year, d.team_name AS team, ROUND(SUM(res.points), 0) AS points
FROM results res
JOIN races r   ON r.session_key = res.session_key
JOIN drivers d ON d.session_key = res.session_key AND d.driver_number = res.driver_number
GROUP BY r.year, d.team_name
ORDER BY r.year, points DESC;

-- name: Pole-to-win conversion rate per season
SELECT r.year,
       COUNT(*) AS races_with_pole,
       SUM(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS pole_sitter_won,
       ROUND(100.0 * SUM(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) / COUNT(*), 1) AS conversion_pct
FROM quali q
JOIN races r   ON r.session_key = q.session_key
JOIN results res ON res.session_key = q.session_key AND res.driver_number = q.driver_number
WHERE q.grid = 1
GROUP BY r.year
ORDER BY r.year;

-- name: Biggest race-day improvers (average places gained from qualifying position, 2023 to 2026, min 30 races)
SELECT d.name_acronym AS driver,
       COUNT(*) AS races,
       ROUND(AVG(q.grid - res.position), 2) AS avg_places_gained
FROM results res
JOIN quali q   ON q.session_key = res.session_key AND q.driver_number = res.driver_number
JOIN drivers d ON d.session_key = res.session_key AND d.driver_number = res.driver_number
WHERE res.position IS NOT NULL
GROUP BY d.name_acronym
HAVING COUNT(*) >= 30
ORDER BY avg_places_gained DESC
LIMIT 10;

-- name: Pit lane time by team, season 2025 (normal stops under 60 s)
SELECT d.team_name AS team,
       COUNT(*) AS stops,
       ROUND(AVG(p.pit_duration), 2) AS avg_pit_lane_s,
       ROUND(MIN(p.pit_duration), 2) AS fastest_s
FROM pit_stops p
JOIN races r   ON r.session_key = p.session_key
JOIN drivers d ON d.session_key = p.session_key AND d.driver_number = p.driver_number
WHERE r.year = 2025 AND p.pit_duration < 60
GROUP BY d.team_name
ORDER BY avg_pit_lane_s;

-- name: Gap to best lap by tyre compound (indicative only: confounded by fuel load and circuit, not a pure tyre comparison)
SELECT compound,
       COUNT(*) AS clean_laps,
       ROUND(AVG(delta_to_best), 3) AS avg_delta_to_best_s,
       ROUND(AVG(tyre_age), 1) AS avg_tyre_age
FROM laps
WHERE is_clean_lap = 1 AND compound IN ('SOFT', 'MEDIUM', 'HARD')
GROUP BY compound
ORDER BY avg_delta_to_best_s;

-- name: Lap-time spread by driver in 2025 (indicative only: includes fuel and tyre effects and differences between circuits)
WITH stats AS (
    SELECT d.name_acronym AS driver,
           COUNT(*) AS laps,
           AVG(l.delta_to_best) AS mean,
           AVG(l.delta_to_best * l.delta_to_best) AS mean_sq
    FROM laps l
    JOIN races r   ON r.session_key = l.session_key
    JOIN drivers d ON d.session_key = l.session_key AND d.driver_number = l.driver_number
    WHERE r.year = 2025 AND l.is_clean_lap = 1
    GROUP BY d.name_acronym
    HAVING COUNT(*) >= 500
)
SELECT driver, laps,
       ROUND(mean, 3) AS avg_gap_to_best_s,
       ROUND(SQRT(mean_sq - mean * mean), 3) AS std_dev_s
FROM stats
ORDER BY std_dev_s
LIMIT 10;

-- name: Championship progression 2025 (running race points, top 5 at season end; excludes sprint points)
WITH per_race AS (
    SELECT r.round, d.name_acronym AS driver, res.points
    FROM results res
    JOIN races r   ON r.session_key = res.session_key
    JOIN drivers d ON d.session_key = res.session_key AND d.driver_number = res.driver_number
    WHERE r.year = 2025
),
running AS (
    SELECT round, driver,
           SUM(points) OVER (PARTITION BY driver ORDER BY round) AS total_points
    FROM per_race
),
final_top AS (
    SELECT driver FROM running WHERE round = (SELECT MAX(round) FROM running)
    ORDER BY total_points DESC LIMIT 5
)
SELECT round, driver, ROUND(total_points, 0) AS total_points
FROM running
WHERE driver IN (SELECT driver FROM final_top) AND round IN (1, 6, 12, 18, 24)
ORDER BY round, total_points DESC;
