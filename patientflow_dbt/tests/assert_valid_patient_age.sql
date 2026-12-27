
SELECT
    appointment_id,
    patient_id,
    age
FROM {{ ref('stg_appointments') }}
WHERE age < 0
