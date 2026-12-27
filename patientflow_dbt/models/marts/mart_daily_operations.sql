WITH appointments AS (

    SELECT *
    FROM {{ ref('fct_appointments') }}

),

daily_metrics AS (

    SELECT
        appointment_date,

        COUNT(*) AS total_appointments,

        COUNT(DISTINCT patient_id)
            AS total_patients,

        SUM(no_show_flag)
            AS total_no_shows,

        COUNT(*) - SUM(no_show_flag)
            AS total_attended,

        ROUND(AVG(waiting_days), 2)
            AS avg_waiting_days,

        SUM(
            CASE
                WHEN waiting_days = 0 THEN 1
                ELSE 0
            END
        ) AS same_day_appointments

    FROM appointments

    GROUP BY appointment_date

)

SELECT
    appointment_date,

    YEAR(appointment_date) AS appointment_year,

    MONTH(appointment_date) AS appointment_month,

    DAYNAME(appointment_date) AS day_of_week,

    DAYOFWEEKISO(appointment_date)
        AS weekday_number,

    CASE
        WHEN DAYOFWEEKISO(appointment_date)
             IN (6, 7)
        THEN 1
        ELSE 0
    END AS is_weekend,

    total_appointments,

    total_patients,

    total_no_shows,

    total_attended,

    ROUND(
        100.0 * total_no_shows
        / NULLIF(total_appointments, 0),
        2
    ) AS no_show_rate_pct,

    ROUND(
        100.0 * total_attended
        / NULLIF(total_appointments, 0),
        2
    ) AS attendance_rate_pct,

    avg_waiting_days,

    same_day_appointments,

    ROUND(
        100.0 * same_day_appointments
        / NULLIF(total_appointments, 0),
        2
    ) AS same_day_rate_pct

FROM daily_metrics