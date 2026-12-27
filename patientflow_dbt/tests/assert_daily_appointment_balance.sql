SELECT
    appointment_date,
    total_appointments,
    total_attended,
    total_no_shows

FROM {{ ref('mart_daily_operations') }}

WHERE total_appointments
    <> total_attended + total_no_shows