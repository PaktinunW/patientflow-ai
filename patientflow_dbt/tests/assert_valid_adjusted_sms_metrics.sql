SELECT *

FROM {{ ref('mart_sms_adjusted_analysis') }}

WHERE total_appointments <= 0

    OR total_no_shows < 0

    OR total_attended < 0

    OR total_patients <= 0

    OR total_patients > total_appointments

    OR no_show_rate_pct < 0

    OR no_show_rate_pct > 100

    OR avg_waiting_days < 0

    OR total_appointments <>
        total_no_shows + total_attended

    OR ABS(
        no_show_rate_pct -
        ROUND(
            100.0 * total_no_shows
            / NULLIF(total_appointments, 0),
            2
        )
    ) > 0.01