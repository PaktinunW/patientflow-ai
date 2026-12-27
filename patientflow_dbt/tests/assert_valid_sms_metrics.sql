SELECT *

FROM {{ ref('mart_sms_reminder_analysis') }}

WHERE total_appointments <= 0

    OR total_patients <= 0

    OR total_patients > total_appointments

    OR total_no_shows < 0

    OR total_attended < 0

    OR total_appointments
        <> total_attended + total_no_shows

    OR no_show_rate_pct NOT BETWEEN 0 AND 100

    OR attendance_rate_pct NOT BETWEEN 0 AND 100

    OR ABS(
        no_show_rate_pct
        + attendance_rate_pct
        - 100
    ) > 0.01

    OR avg_waiting_days < 0

    OR same_day_appointments < 0

    OR same_day_appointments > total_appointments

    OR same_day_rate_pct NOT BETWEEN 0 AND 100