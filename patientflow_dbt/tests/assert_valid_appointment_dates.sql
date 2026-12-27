
SELECT
    appointment_id,
    scheduled_at,
    appointment_date
FROM {{ ref('stg_appointments') }}
WHERE appointment_date < TO_DATE(scheduled_at)
