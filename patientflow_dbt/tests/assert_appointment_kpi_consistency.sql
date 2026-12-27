SELECT *
FROM {{ ref('mart_appointment_kpis') }}

WHERE total_appointments <= 0

    OR total_patients <= 0

    OR total_patients > total_appointments

    OR total_no_shows < 0

    OR total_attended < 0

    OR total_appointments <>
       total_no_shows + total_attended

    OR no_show_rate_pct NOT BETWEEN 0 AND 100

    OR attendance_rate_pct NOT BETWEEN 0 AND 100

    OR ABS(
        no_show_rate_pct + attendance_rate_pct - 100
    ) > 0.01

    OR no_show_rate_pct <> ROUND(
        100.0 * total_no_shows
        / NULLIF(total_appointments, 0), 2
    )