WITH appointment_data AS (

    SELECT
        appointment_id,
        patient_id,
        waiting_days,
        sms_received,
        no_show_flag

    FROM {{ ref('fct_appointments') }}

),

segmented AS (

    SELECT
        *,

        CASE
            WHEN waiting_days = 0 THEN 'Same Day'
            WHEN waiting_days <= 3 THEN '1-3 Days'
            WHEN waiting_days <= 7 THEN '4-7 Days'
            WHEN waiting_days <= 14 THEN '8-14 Days'
            WHEN waiting_days <= 30 THEN '15-30 Days'
            ELSE '31+ Days'
        END AS waiting_time_segment,

        CASE
            WHEN waiting_days = 0 THEN 1
            WHEN waiting_days <= 3 THEN 2
            WHEN waiting_days <= 7 THEN 3
            WHEN waiting_days <= 14 THEN 4
            WHEN waiting_days <= 30 THEN 5
            ELSE 6
        END AS segment_order

    FROM appointment_data

),

aggregated AS (

    SELECT
        segment_order,
        waiting_time_segment,
        sms_received,

        CASE
            WHEN sms_received = 1 THEN 'SMS Received'
            ELSE 'No SMS'
        END AS reminder_status,

        COUNT(*) AS total_appointments,

        COUNT(DISTINCT patient_id) AS total_patients,

        SUM(no_show_flag) AS total_no_shows,

        COUNT(*) - SUM(no_show_flag)
            AS total_attended,

        ROUND(
            100.0 * SUM(no_show_flag)
            / NULLIF(COUNT(*), 0),
            2
        ) AS no_show_rate_pct,

        ROUND(AVG(waiting_days), 2)
            AS avg_waiting_days

    FROM segmented

    GROUP BY
        segment_order,
        waiting_time_segment,
        sms_received

)

SELECT *
FROM aggregated