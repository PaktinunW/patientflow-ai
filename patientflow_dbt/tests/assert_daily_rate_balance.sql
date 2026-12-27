SELECT
    appointment_date,
    no_show_rate_pct,
    attendance_rate_pct

FROM {{ ref('mart_daily_operations') }}

WHERE ABS(
    no_show_rate_pct
    + attendance_rate_pct
    - 100
) > 0.01