SELECT
    appointment_id,
    waiting_days
FROM {{ ref('int_appointment_features') }}
WHERE waiting_days < 0