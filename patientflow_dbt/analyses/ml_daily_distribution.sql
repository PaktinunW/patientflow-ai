WITH training_data AS (

    SELECT *
    FROM {{ ref('mart_ml_training_dataset') }}

),

daily_distribution AS (

    SELECT
        appointment_date,

        COUNT(*) AS total_appointments,

        COUNT(DISTINCT patient_id)
            AS total_patients,

        SUM(no_show_flag)
            AS total_no_shows,

        COUNT(*) - SUM(no_show_flag)
            AS total_attended,

        ROUND(
            100.0 * SUM(no_show_flag)
            / NULLIF(COUNT(*), 0),
            2
        ) AS no_show_rate_pct,

        ROUND(AVG(waiting_days), 2)
            AS avg_waiting_days

    FROM training_data

    GROUP BY appointment_date

)

SELECT
    *,

    SUM(total_appointments) OVER (
        ORDER BY appointment_date
        ROWS BETWEEN UNBOUNDED PRECEDING
        AND CURRENT ROW
    ) AS cumulative_appointments,

    ROUND(
        100.0 * SUM(total_appointments) OVER (
            ORDER BY appointment_date
            ROWS BETWEEN UNBOUNDED PRECEDING
            AND CURRENT ROW
        )
        / NULLIF(SUM(total_appointments) OVER (), 0),
        2
    ) AS cumulative_pct

FROM daily_distribution

ORDER BY appointment_date