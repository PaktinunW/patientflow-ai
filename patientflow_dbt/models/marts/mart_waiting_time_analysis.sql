WITH appointments AS (

    SELECT *
    FROM {{ ref('fct_appointments') }}

),

segmented AS (

    SELECT
        appointment_id,
        patient_id,
        waiting_days,
        no_show_flag,

        CASE
            WHEN waiting_days = 0 THEN 'Same Day'
            WHEN waiting_days BETWEEN 1 AND 3 THEN 'Very Short'
            WHEN waiting_days BETWEEN 4 AND 7 THEN 'Short'
            WHEN waiting_days BETWEEN 8 AND 14 THEN 'Medium'
            WHEN waiting_days BETWEEN 15 AND 30 THEN 'Long'
            WHEN waiting_days >= 31 THEN 'Very Long'
            ELSE 'Unknown'
        END AS waiting_time_segment,

        CASE
            WHEN waiting_days = 0 THEN 1
            WHEN waiting_days BETWEEN 1 AND 3 THEN 2
            WHEN waiting_days BETWEEN 4 AND 7 THEN 3
            WHEN waiting_days BETWEEN 8 AND 14 THEN 4
            WHEN waiting_days BETWEEN 15 AND 30 THEN 5
            WHEN waiting_days >= 31 THEN 6
            ELSE 7
        END AS segment_order

    FROM appointments

)

SELECT
    segment_order,
    waiting_time_segment,

    COUNT(*) AS total_appointments,

    COUNT(DISTINCT patient_id) AS total_patients,

    SUM(no_show_flag) AS total_no_shows,

    COUNT(*) - SUM(no_show_flag) AS total_attended,

    ROUND(
        100.0 * SUM(no_show_flag)
        / NULLIF(COUNT(*), 0),
        2
    ) AS no_show_rate_pct,

    ROUND(AVG(waiting_days), 2) AS avg_waiting_days,

    MIN(waiting_days) AS min_waiting_days,

    MAX(waiting_days) AS max_waiting_days

FROM segmented

GROUP BY
    segment_order,
    waiting_time_segment