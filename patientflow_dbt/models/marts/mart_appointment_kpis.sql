WITH appointments AS (

    SELECT *
    FROM {{ ref('fct_appointments') }}

)

SELECT
    COUNT(*) AS total_appointments,

    COUNT(DISTINCT patient_id) AS total_patients,

    SUM(no_show_flag) AS total_no_shows,

    COUNT(*) - SUM(no_show_flag) AS total_attended,

    ROUND(AVG(no_show_flag) * 100, 2)
        AS no_show_rate_pct,

    ROUND((1 - AVG(no_show_flag)) * 100, 2)
        AS attendance_rate_pct,

    ROUND(AVG(waiting_days), 2)
        AS avg_waiting_days,

    MIN(waiting_days) AS min_waiting_days,

    MAX(waiting_days) AS max_waiting_days,

    MIN(appointment_date) AS first_appointment_date,

    MAX(appointment_date) AS last_appointment_date

FROM appointments