WITH appointments AS (

    SELECT *
    FROM {{ ref('fct_appointments') }}

),

sms_analysis AS (

    SELECT
        sms_received,

        CASE
            WHEN sms_received = 1 THEN 'SMS Received'
            WHEN sms_received = 0 THEN 'No SMS'
            ELSE 'Unknown'
        END AS reminder_status,

        COUNT(*) AS total_appointments,

        COUNT(DISTINCT patient_id) AS total_patients,

        SUM(no_show_flag) AS total_no_shows,

        COUNT(*) - SUM(no_show_flag) AS total_attended,

        ROUND(
            100.0 * SUM(no_show_flag)
            / NULLIF(COUNT(*), 0), 2
        ) AS no_show_rate_pct,

        ROUND(
            100.0 * (COUNT(*) - SUM(no_show_flag))
            / NULLIF(COUNT(*), 0), 2
        ) AS attendance_rate_pct,

        ROUND(AVG(waiting_days), 2)
            AS avg_waiting_days,

        SUM(same_day_appointment)
            AS same_day_appointments,

        ROUND(
            100.0 * SUM(same_day_appointment)
            / NULLIF(COUNT(*), 0), 2
        ) AS same_day_rate_pct

    FROM appointments

    GROUP BY sms_received

)

SELECT *
FROM sms_analysis