SELECT
    appointment_id,
    scheduled_at,
    appointment_date,
    waiting_days
FROM {{ ref('int_appointment_features') }}
WHERE waiting_days <> DATEDIFF(
    'day',
    TO_DATE(scheduled_at),
    appointment_date
)