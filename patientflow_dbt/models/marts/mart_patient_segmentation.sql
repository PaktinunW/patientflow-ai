WITH appointments AS (

    SELECT *
    FROM {{ ref('fct_appointments') }}

),

patient_metrics AS (

    SELECT
        patient_id,

        COUNT(*) AS total_appointments,

        SUM(no_show_flag) AS total_no_shows,

        COUNT(*) - SUM(no_show_flag)
            AS total_attended,

        ROUND(AVG(waiting_days), 2)
            AS avg_waiting_days,

        MIN(appointment_date)
            AS first_appointment_date,

        MAX(appointment_date)
            AS last_appointment_date

    FROM appointments

    GROUP BY patient_id

),

patient_rates AS (

    SELECT
        *,

        100.0 * total_no_shows
            / NULLIF(total_appointments, 0)
            AS no_show_rate_pct

    FROM patient_metrics

),

segmented AS (

    SELECT
        *,

        CASE
            WHEN total_appointments = 1
                THEN 'Limited History'

            WHEN total_no_shows = 0
                THEN 'Consistent Attendance'

            WHEN no_show_rate_pct < 25
                THEN 'Low No-Show'

            WHEN no_show_rate_pct < 50
                THEN 'Moderate No-Show'

            ELSE 'High No-Show'

        END AS patient_segment

    FROM patient_rates

)

SELECT
    patient_id,
    total_appointments,
    total_no_shows,
    total_attended,
    ROUND(no_show_rate_pct, 2)
        AS no_show_rate_pct,
    avg_waiting_days,
    first_appointment_date,
    last_appointment_date,
    patient_segment

FROM segmented